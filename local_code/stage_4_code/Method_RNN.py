'''
Concrete method class for the Stage 4-2 / 4-3 text classification task.

    tokens -> Embedding(vocab, E) -> Dropout -> RNN / GRU / LSTM (H, L layers)
           -> pooling over the time steps -> Dropout -> Linear(H', 2) -> logits

`rnn_type` selects the recurrent unit ('rnn', 'gru' or 'lstm'); every other setting is
shared, so each ablation row changes exactly one thing.

Changes with respect to the first version:

  * 'last' pooling of a bidirectional encoder now concatenates the forward state at the last
    real token with the backward state at the first token (`Recurrent_Encoder.final_features`).
  * The initial weights are seeded together with the batches (`reset_parameters_with_seed`,
    called at the start of `train_model`), so "same seed" really means the same start.
  * Inter-layer dropout is a separate setting (`interlayer_dropout`, default 0.0), so the
    depth ablation changes the depth only.
  * The class defaults are the values of Table 1 (batch size 128, 10 epochs).
  * The test set is run through the network once; `run()` also returns the number of epochs
    run, the best epoch, the best validation accuracy and the mean time per epoch.
  * `train(mode=...)` works, and `train(X, y, X_val, y_val)` keeps the validation data.
  * `predict_text` has the attributes it needs (`max_length`, `vocabulary`).
  * Optional `eval_mode_train_metrics`: also measure the training loss in eval mode at the end
    of every epoch, which makes the train / validation curves directly comparable.
'''

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from local_code.base_class.method import method
from local_code.stage_4_code.Checkpoint import (STOP, TrainingCheckpointer, capture_rng_state,
                                                restore_rng_state)
from local_code.stage_4_code.Recurrent_Network import Recurrent_Encoder, check_rnn_type
from local_code.stage_4_code.Text_Utils import UNK_INDEX, pad_sequences, tokenize


class _IndexDataset(Dataset):
    '''A minimal dataset that returns (token indices, label) pairs'''

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], int(self.y[index])


def _collate_batch(batch):
    '''Pad the reviews of one mini batch to the longest review of that batch'''
    sequences = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.int64)
    padded, lengths = pad_sequences(sequences)
    return padded, lengths, labels


class Method_RNN(method, nn.Module):
    # ---- architecture --------------------------------------------------------------
    rnn_type = 'rnn'            # 'rnn' | 'gru' | 'lstm'
    embedding_dim = 128
    hidden_size = 128
    num_layers = 1
    bidirectional = False
    pooling = 'last'            # 'last' | 'mean' | 'max'
    embedding_dropout = 0.2
    dropout = 0.3               # on the pooled feature vector
    interlayer_dropout = 0.0    # between stacked recurrent layers (0 keeps depth a single factor)
    lstm_forget_bias = 1.0
    freeze_embedding = False

    # ---- data ------------------------------------------------------------------------
    vocab_size = None
    n_class = 2
    pad_index = 0
    max_length = 300
    vocabulary = None

    # ---- optimisation (the values of Table 1) -------------------------------------------
    learning_rate = 1e-3
    weight_decay = 0.0
    batch_size = 128
    max_epoch = 10
    grad_clip = 1.0
    early_stop_patience = 3
    seed = 1
    seed_initialisation = True
    eval_mode_train_metrics = False
    verbose = True
    checkpoint_path = None      # set it to get a checkpoint after every epoch and resume
    train_seconds_total = 0.0

    # ---- recorded training process -------------------------------------------------
    history = None
    best_epoch = None
    best_val_accuracy = None

    def __init__(self, mName=None, mDescription=None, vocab_size=None, n_class=None):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        if vocab_size is not None:
            self.vocab_size = int(vocab_size)
        if n_class is not None:
            self.n_class = int(n_class)
        if self.vocab_size is None:
            raise ValueError('the vocabulary size must be set before the model is built')

        torch.manual_seed(int(self.seed))
        self.embedding = nn.Embedding(int(self.vocab_size), int(self.embedding_dim),
                                      padding_idx=int(self.pad_index))
        self.embedding.weight.requires_grad_(not bool(self.freeze_embedding))
        self.recurrent = Recurrent_Encoder(self.rnn_type, self.embedding_dim, self.hidden_size,
                                           num_layers=self.num_layers,
                                           bidirectional=self.bidirectional,
                                           dropout=self.interlayer_dropout,
                                           forget_bias=self.lstm_forget_bias)
        self.classifier = nn.Linear(self.recurrent.output_size(), int(self.n_class))
        self.loss_function = nn.CrossEntropyLoss()

        self.history = self._empty_history()
        self.best_epoch = None

        self.device_request = None
        self._device = torch.device('cpu')
        self.device = None

    @staticmethod
    def _empty_history():
        return {'epoch': [], 'train_loss': [], 'train_accuracy': [],
                'train_loss_eval': [], 'train_accuracy_eval': [],
                'val_loss': [], 'val_accuracy': [], 'epoch_time': []}

    def reset_parameters_with_seed(self):
        '''Seed torch and re-draw every weight, so the initial point depends on `seed` only'''
        torch.manual_seed(int(self.seed))
        self.embedding.reset_parameters()
        self.recurrent.reset_parameters()
        self.classifier.reset_parameters()

    # ------------------------------------------------------------------ device
    def _resolve_device(self):
        requested = self.device_request
        if isinstance(requested, str) and requested:
            return torch.device(requested)
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @property
    def device(self):
        return self._device

    @device.setter
    def device(self, value):
        self.device_request = value
        self._device = self._resolve_device()
        self.to(self._device)

    def device_summary(self):
        name = ''
        if self.device.type == 'cuda':
            try:
                name = torch.cuda.get_device_name(self.device)
            except Exception:
                name = ''
        return str(self.device) + (' (' + name + ')' if name else '')

    def count_parameters(self):
        return int(sum(parameter.numel() for parameter in self.parameters()
                       if parameter.requires_grad))

    # ------------------------------------------------------------------ forward
    def forward(self, x, lengths=None):
        '''
        x       : [batch, time] token indices, right padded with `pad_index`
        lengths : [batch] number of real tokens of every review (inferred from x if omitted)
        '''
        if lengths is None:
            lengths = (x != int(self.pad_index)).sum(dim=1)
        lengths = torch.clamp(lengths, min=1)

        embedded = self.embedding(x)
        embedded = nn.functional.dropout(embedded, p=float(self.embedding_dropout),
                                         training=self.training)

        output, _ = self.recurrent(embedded, lengths)

        pooling = str(self.pooling).lower()
        if pooling == 'last':
            features = self.recurrent.final_features(output, lengths)
        elif pooling in ('mean', 'max'):
            mask = (torch.arange(x.size(1), device=x.device).unsqueeze(0)
                    < lengths.unsqueeze(1)).unsqueeze(-1)
            if pooling == 'mean':
                features = (output * mask).sum(dim=1) / lengths.unsqueeze(1).to(output.dtype)
            else:
                features = output.masked_fill(~mask, -1e9).max(dim=1)[0]
        else:
            raise ValueError('unsupported pooling: ' + str(self.pooling))

        features = nn.functional.dropout(features, p=float(self.dropout), training=self.training)
        return self.classifier(features)

    # ------------------------------------------------------------------ evaluation helpers
    def _predict_logits(self, X):
        '''Logits of every review, computed in eval mode without gradients'''
        self.eval()
        loader = DataLoader(_IndexDataset(X, [0] * len(X)), batch_size=max(self.batch_size, 256),
                            shuffle=False, collate_fn=_collate_batch)
        logits = []
        with torch.no_grad():
            for batch_X, lengths, _ in loader:
                logits.append(self.forward(batch_X.to(self.device),
                                           lengths.to(self.device)).cpu())
        return torch.cat(logits, dim=0)

    def _evaluate_split(self, X, y):
        '''Loss and accuracy of one split, without updating any parameter'''
        if X is None or len(X) == 0:
            return float('nan'), float('nan')
        logits = self._predict_logits(X)
        labels = torch.as_tensor(np.asarray(y), dtype=torch.int64)
        loss = self.loss_function(logits, labels).item()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        return loss, accuracy

    # ------------------------------------------------------------------ training
    def _training_signature(self, n_train, n_val):
        config = self.config_summary()
        config.pop('device', None)
        return {'config': config, 'n_train': int(n_train), 'n_val': int(n_val)}

    def train_model(self, X, y, X_val=None, y_val=None):
        '''
        Mini-batch training with Adam, gradient clipping and early stopping.

        When `checkpoint_path` is set, a checkpoint is written after every epoch and an
        existing checkpoint of the same configuration is resumed (see Checkpoint.py).
        '''
        checkpointer = None
        resumed = None
        if self.checkpoint_path:
            checkpointer = TrainingCheckpointer(
                self.checkpoint_path,
                self._training_signature(len(X), 0 if X_val is None else len(X_val)))
            resumed = checkpointer.load()

        optimizer = torch.optim.Adam([parameter for parameter in self.parameters()
                                      if parameter.requires_grad],
                                     lr=float(self.learning_rate),
                                     weight_decay=float(self.weight_decay))
        loader = DataLoader(_IndexDataset(X, y), batch_size=int(self.batch_size),
                            shuffle=True, collate_fn=_collate_batch, drop_last=False)

        best_val_accuracy = -float('inf')
        best_val_loss = float('inf')
        best_state = None
        patience_count = 0
        done_training = False
        start_epoch = 1
        elapsed_before = 0.0

        if resumed is not None:
            self.load_state_dict(resumed['model'])
            optimizer.load_state_dict(resumed['optimizer'])
            self.history = resumed['history']
            self.best_epoch = resumed['best_epoch']
            best_state = resumed['best_state']
            best_val_accuracy = resumed['best_val_accuracy']
            best_val_loss = resumed['best_val_loss']
            patience_count = resumed['patience_count']
            done_training = resumed['done_training']
            elapsed_before = resumed['elapsed']
            start_epoch = int(resumed['epoch']) + 1
            restore_rng_state(resumed['rng'])
            print('  resumed from the checkpoint of epoch ' + str(resumed['epoch'])
                  + (' (training had already finished)' if done_training else ''))
        else:
            if self.seed_initialisation:
                self.reset_parameters_with_seed()
            torch.manual_seed(int(self.seed))
            np.random.seed(int(self.seed))
            self.history = self._empty_history()
            self.best_epoch = None
            self.best_val_accuracy = None

        session_start = time.time()

        for epoch in range(start_epoch, int(self.max_epoch) + 1):
            if done_training:
                break
            epoch_start = time.time()
            nn.Module.train(self)
            total_loss, correct, total = 0.0, 0, 0
            for batch_X, lengths, batch_y in loader:
                batch_X = batch_X.to(self.device)
                lengths = lengths.to(self.device)
                batch_y = batch_y.to(self.device)

                logits = self.forward(batch_X, lengths)
                loss = self.loss_function(logits, batch_y)

                # check here for the gradient init doc:
                # https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html
                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.parameters(), float(self.grad_clip))
                optimizer.step()

                total_loss += loss.item() * batch_X.shape[0]
                correct += (logits.argmax(dim=1) == batch_y).sum().item()
                total += batch_X.shape[0]

            # running average over the epoch, measured in train mode (dropout active)
            train_loss, train_accuracy = total_loss / total, correct / total
            val_loss, val_accuracy = self._evaluate_split(X_val, y_val)
            if self.eval_mode_train_metrics:
                train_loss_eval, train_accuracy_eval = self._evaluate_split(X, y)
            else:
                train_loss_eval, train_accuracy_eval = float('nan'), float('nan')

            self.history['epoch'].append(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_accuracy)
            self.history['train_loss_eval'].append(train_loss_eval)
            self.history['train_accuracy_eval'].append(train_accuracy_eval)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_accuracy)
            self.history['epoch_time'].append(time.time() - epoch_start)

            if self.verbose:
                print('Epoch: ' + str(epoch) + '/' + str(self.max_epoch)
                      + ', train loss: ' + str(round(train_loss, 4))
                      + ', train accuracy: ' + str(round(train_accuracy, 4))
                      + ', validation loss: ' + str(round(val_loss, 4))
                      + ', validation accuracy: ' + str(round(val_accuracy, 4))
                      + ', ' + str(round(self.history['epoch_time'][-1], 1)) + 's', flush=True)

            if X_val is not None and self.early_stop_patience and self.early_stop_patience > 0:
                # the kept checkpoint is the one with the best validation ACCURACY; the
                # validation loss only breaks ties
                improved = (val_accuracy > best_val_accuracy + 1e-6) or (
                    abs(val_accuracy - best_val_accuracy) <= 1e-6 and val_loss < best_val_loss - 1e-6)
                if improved:
                    best_val_accuracy = val_accuracy
                    best_val_loss = val_loss
                    best_state = {key: value.detach().clone().cpu()
                                  for key, value in self.state_dict().items()}
                    self.best_epoch = epoch
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= int(self.early_stop_patience):
                        print('early stopping at epoch ' + str(epoch) + ', restoring epoch '
                              + str(self.best_epoch))
                        done_training = True
            if epoch >= int(self.max_epoch):
                done_training = True

            if checkpointer is not None:
                checkpointer.save({
                    'epoch': epoch, 'done_training': done_training,
                    'model': self.state_dict(), 'optimizer': optimizer.state_dict(),
                    'history': self.history, 'best_state': best_state,
                    'best_epoch': self.best_epoch, 'best_val_accuracy': best_val_accuracy,
                    'best_val_loss': best_val_loss, 'patience_count': patience_count,
                    'elapsed': elapsed_before + (time.time() - session_start),
                    'rng': capture_rng_state()})
            self.train_seconds_total = elapsed_before + (time.time() - session_start)
            if not done_training:
                STOP.check()            # raises TrainingInterrupted after the checkpoint is safe

        self.train_seconds_total = elapsed_before + (time.time() - session_start)
        if X_val is not None and best_state is not None:
            self.load_state_dict(best_state)
            self.best_val_accuracy = float(best_val_accuracy)
        elif X_val is not None and self.best_epoch is None and self.history['val_accuracy']:
            self.best_epoch = int(np.argmax(self.history['val_accuracy'])) + 1
            self.best_val_accuracy = float(max(self.history['val_accuracy']))

    # The template calls the training entry point `train`, while torch's nn.Module also has
    # `train(mode)` (nn.Module.eval() calls self.train(False)).  Both call styles work.
    def train(self, X=True, y=None, X_val=None, y_val=None, mode=None):
        if mode is not None:
            return nn.Module.train(self, bool(mode))
        if isinstance(X, bool):
            return nn.Module.train(self, X)
        if y is None:
            raise TypeError('train() expects the training data, use train_model() instead')
        return self.train_model(X, y, X_val, y_val)

    # ------------------------------------------------------------------ inference
    def predict_proba(self, X):
        '''Class probability distribution of every review'''
        return torch.softmax(self._predict_logits(X), dim=1)

    def test(self, X):
        '''Predict the labels of a list of token index sequences'''
        return self._predict_logits(X).argmax(dim=1)

    def predict_text(self, texts, vocabulary=None, **tokenizer_options):
        '''Classify raw review strings, used by the qualitative examples of the report'''
        vocabulary = vocabulary or self.vocabulary
        if vocabulary is None:
            raise ValueError('a vocabulary is needed to tokenise raw text')
        indices = [vocabulary.encode(tokenize(text, **tokenizer_options))[:self.max_length]
                   or [UNK_INDEX] for text in texts]
        probabilities = self.predict_proba(indices)
        return probabilities.argmax(dim=1).numpy(), probabilities.numpy()

    def config_summary(self):
        return {'task': 'text classification',
                'rnn_type': check_rnn_type(self.rnn_type),
                'embedding_dim': int(self.embedding_dim),
                'hidden_size': int(self.hidden_size),
                'num_layers': int(self.num_layers),
                'bidirectional': bool(self.bidirectional),
                'pooling': str(self.pooling),
                'dropout': float(self.dropout),
                'embedding_dropout': float(self.embedding_dropout),
                'interlayer_dropout': float(self.interlayer_dropout),
                'lstm_forget_bias': self.lstm_forget_bias,
                'learning_rate': float(self.learning_rate),
                'weight_decay': float(self.weight_decay),
                'batch_size': int(self.batch_size),
                'max_epoch': int(self.max_epoch),
                'early_stop_patience': int(self.early_stop_patience),
                'grad_clip': float(self.grad_clip),
                'seed': int(self.seed),
                'trainable_parameters': self.count_parameters(),
                'device': self.device_summary()}

    def run(self):
        print('method running...')
        print('training device: ' + self.device_summary() + ', torch ' + torch.__version__)
        self.vocabulary = self.data.get('vocabulary')

        train_split = self.data['train']
        validation_split = self.data.get('validation')
        test_split = self.data['test']

        print('--start training...')
        self.train_model(train_split['X'], train_split['y'],
                         validation_split['X'] if validation_split else None,
                         validation_split['y'] if validation_split else None)
        self.method_training_time = self.train_seconds_total

        print('--start testing...')
        test_start_time = time.time()
        logits = self._predict_logits(test_split['X'])      # the test set is run once
        labels = torch.as_tensor(np.asarray(test_split['y']), dtype=torch.int64)
        pred_proba = torch.softmax(logits, dim=1)
        pred_y = logits.argmax(dim=1)
        test_loss = self.loss_function(logits, labels).item()
        test_accuracy = (pred_y == labels).float().mean().item()
        self.method_testing_time = time.time() - test_start_time

        epoch_times = self.history['epoch_time']
        print('training time: ' + str(round(self.method_training_time, 2)) + 's')
        print('testing accuracy: ' + str(round(test_accuracy, 4)))
        return {'pred_y': pred_y.numpy(),
                'true_y': np.asarray(test_split['y']),
                'pred_proba': pred_proba.numpy(),
                'history': self.history,
                'config': self.config_summary(),
                'training_time': self.method_training_time,
                'testing_time': self.method_testing_time,
                'time_per_epoch': float(np.mean(epoch_times)) if epoch_times else float('nan'),
                'test_loss': test_loss,
                'test_accuracy': test_accuracy,
                'best_epoch': self.best_epoch,
                'best_val_accuracy': self.best_val_accuracy,
                'n_epochs_run': len(self.history['epoch'])}