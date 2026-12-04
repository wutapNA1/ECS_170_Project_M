'''
Hand-written recurrent encoders shared by the two Stage 4 methods.

PyTorch's `nn.RNN` / `nn.GRU` / `nn.LSTM` are fused kernels.  On the ROCm build used for
this project every new (batch, length) shape triggers a MIOpen kernel search of several
seconds, which makes variable length mini-batches unusably slow.  Building the recurrence
out of `nn.RNNCell` / `nn.GRUCell` / `nn.LSTMCell` avoids that problem, and it makes the
"write your own RNN" part of Stage 4 explicit.  The cells are PyTorch's own; the loop over
the time steps, the padding mask, the stacking and the bidirectional pass are implemented
here:

    h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)                  (vanilla RNN)
    r_t, z_t = sigmoid(...),  h_t = (1 - z_t) * n_t + z_t * h_{t-1}    (GRU)
    i_t, f_t, o_t, g_t,  c_t = f_t * c_{t-1} + i_t * g_t,              (LSTM)
                         h_t = o_t * tanh(c_t)

Changes with respect to the first version:

  * `final_features` returns the correct sentence vector of a bidirectional encoder: the
    forward state at the last real token concatenated with the backward state at the FIRST
    token (where the backward direction has read the whole sequence).  Reading both halves
    at the last position, as before, gave the backward half a single token of context.
  * `dropout` is applied between stacked layers only, and the methods pass 0.0 by default,
    so the "two layers" ablation changes the depth and nothing else.
  * The LSTM forget gate bias is initialised to `forget_bias` (default 1.0), the usual
    setting that keeps the memory open at the start of training.  Pass `forget_bias=None`
    to keep the PyTorch default initialisation.
  * `last_state` is no longer stored on the module (it kept the autograd graph alive).
'''

import torch
import torch.nn as nn

SUPPORTED_RNN_TYPES = ('rnn', 'gru', 'lstm')


def check_rnn_type(rnn_type):
    name = str(rnn_type).lower()
    if name not in SUPPORTED_RNN_TYPES:
        raise ValueError('unsupported recurrent unit: ' + str(rnn_type)
                         + ' (expected one of ' + ', '.join(SUPPORTED_RNN_TYPES) + ')')
    return name


def _build_cell(rnn_type, input_size, hidden_size):
    name = check_rnn_type(rnn_type)
    if name == 'rnn':
        # check here for the nn.RNNCell doc:
        # https://pytorch.org/docs/stable/generated/torch.nn.RNNCell.html
        return nn.RNNCell(input_size, hidden_size, nonlinearity='tanh')
    if name == 'gru':
        # check here for the nn.GRUCell doc:
        # https://pytorch.org/docs/stable/generated/torch.nn.GRUCell.html
        return nn.GRUCell(input_size, hidden_size)
    # check here for the nn.LSTMCell doc:
    # https://pytorch.org/docs/stable/generated/torch.nn.LSTMCell.html
    return nn.LSTMCell(input_size, hidden_size)


class Recurrent_Encoder(nn.Module):
    '''
    A stack of recurrent layers, optionally bidirectional.

    forward(x, lengths=None, state=None) returns (output, state) where
        x      : [batch, time, input_size]
        output : [batch, time, hidden_size * directions]; the backward half at position t
                 has read the tokens t .. length-1 of the sequence
        state  : list (one entry per layer) of per-direction (h, c) pairs, used by the
                 incremental decoding of the language model.
    '''

    def __init__(self, rnn_type, input_size, hidden_size, num_layers=1, bidirectional=False,
                 dropout=0.0, forget_bias=1.0):
        super().__init__()
        self.rnn_type = check_rnn_type(rnn_type)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout = float(dropout)          # between stacked layers only
        self.directions = 2 if self.bidirectional else 1

        self.cells = nn.ModuleList()
        for layer in range(self.num_layers):
            layer_input = self.input_size if layer == 0 else self.hidden_size * self.directions
            layer_cells = nn.ModuleList([_build_cell(self.rnn_type, layer_input,
                                                    self.hidden_size)
                                         for _ in range(self.directions)])
            self.cells.append(layer_cells)

        self.forget_bias = None if forget_bias is None else float(forget_bias)
        self._apply_forget_bias()

    def reset_parameters(self):
        '''Re-draw every weight (the caller seeds torch first, so the result is reproducible)'''
        for layer_cells in self.cells:
            for cell in layer_cells:
                cell.reset_parameters()
        self._apply_forget_bias()

    def _apply_forget_bias(self):
        if self.rnn_type == 'lstm' and self.forget_bias is not None:
            self._init_forget_bias(self.forget_bias)

    def _init_forget_bias(self, value):
        '''LSTMCell biases are ordered [input, forget, cell, output]'''
        size = self.hidden_size
        with torch.no_grad():
            for layer_cells in self.cells:
                for cell in layer_cells:
                    cell.bias_ih[size:2 * size].fill_(value)
                    cell.bias_hh[size:2 * size].zero_()

    # ------------------------------------------------------------------ states
    def initial_state(self, batch_size, device=None):
        '''Zero states, one (h, c) pair per layer and direction (c is None for RNN / GRU)'''
        device = device or next(self.parameters()).device
        states = []
        for _ in range(self.num_layers):
            directions = []
            for _ in range(self.directions):
                hidden = torch.zeros(batch_size, self.hidden_size, device=device)
                memory = (torch.zeros(batch_size, self.hidden_size, device=device)
                          if self.rnn_type == 'lstm' else None)
                directions.append((hidden, memory))
            states.append(directions)
        return states

    @staticmethod
    def _step(cell, input_t, state):
        '''One cell step; returns the new (h, c) pair'''
        hidden, memory = state
        if isinstance(cell, nn.LSTMCell):
            hidden, memory = cell(input_t, (hidden, memory))
        else:
            hidden = cell(input_t, hidden)
            memory = None
        return hidden, memory

    # ------------------------------------------------------------------ forward
    def forward(self, x, lengths=None, state=None):
        batch_size, n_step = x.shape[0], x.shape[1]
        if state is None:
            state = self.initial_state(batch_size, x.device)

        if lengths is None:
            mask = None
        else:
            positions = torch.arange(n_step, device=x.device).unsqueeze(0)
            mask = positions < lengths.unsqueeze(1)

        layer_input = x
        new_state = []
        for layer in range(self.num_layers):
            direction_outputs = []
            layer_state = []
            for direction in range(self.directions):
                cell = self.cells[layer][direction]
                hidden, memory = state[layer][direction]
                steps = range(n_step) if direction == 0 else range(n_step - 1, -1, -1)
                outputs = [None] * n_step
                for step in steps:
                    input_t = layer_input[:, step, :]
                    new_hidden, new_memory = self._step(cell, input_t, (hidden, memory))
                    if mask is not None:
                        # a padded position never changes the state
                        keep = mask[:, step].unsqueeze(1)
                        new_hidden = torch.where(keep, new_hidden, hidden)
                        if new_memory is not None:
                            new_memory = torch.where(keep, new_memory, memory)
                    hidden, memory = new_hidden, new_memory
                    outputs[step] = hidden
                direction_outputs.append(torch.stack(outputs, dim=1))
                layer_state.append((hidden, memory))
            layer_output = (torch.cat(direction_outputs, dim=2) if self.directions == 2
                            else direction_outputs[0])
            if self.dropout > 0 and layer < self.num_layers - 1:
                layer_output = nn.functional.dropout(layer_output, p=self.dropout,
                                                     training=self.training)
            layer_input = layer_output
            new_state.append(layer_state)

        return layer_input, new_state

    # ------------------------------------------------------------------ helpers
    def output_size(self):
        return self.hidden_size * self.directions

    def final_features(self, output, lengths):
        '''
        One vector per sequence.

        Unidirectional: the state of the last real token.
        Bidirectional : [forward state at position length-1, backward state at position 0],
                        i.e. the two directions after they have read the whole sequence.
        '''
        size = self.hidden_size
        lengths = torch.clamp(lengths, min=1)
        index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, size)
        forward_part = output[:, :, :size].gather(1, index).squeeze(1)
        if self.directions == 1:
            return forward_part
        backward_part = output[:, 0, size:]
        return torch.cat([forward_part, backward_part], dim=1)