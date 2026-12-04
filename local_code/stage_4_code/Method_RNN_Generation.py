'''
Concrete method class for the Stage 4-4 text generation task.

    previous words -> Embedding(vocab, E) -> RNN / GRU / LSTM -> Linear(H', vocab) -> P(next word)

A joke is wrapped into `<bos> ... <eos>`; generation stops when `<eos>` is sampled.

Changes with respect to the first version:

  * Next-word accuracy is correct tokens / target tokens (it was divided by the number of
    jokes).
  * Loss and perplexity are token weighted: PPL = exp(sum of token losses / number of tokens),
    for the training curve as well as for the validation set (padding ignored).
  * Weights are seeded together with the batches, so "same seed" means the same start.
  * `interlayer_dropout` (default 0.0) is separate from the input / output `dropout`, so the
    depth ablation changes the depth only.
  * Class defaults are the values of Table 1 (dropout 0.5).
  * `run()` also reports unigram / bigram perplexity and majority-word accuracy as baselines,
    the epochs run, the best epoch and the mean time per epoch.
  * Sampling: defaults temperature 0.8 and top-k 20 (class attributes `sample_temperature`,
    `sample_top_k`; the values used are returned by `sampling_config()`), <pad> and <bos>
    are never sampled, <unk> only with `allow_unk=True`.  The result contains `finished`
    (an <eos> was sampled), `n_tokens` (words written, without <eos>) and the prompt tokens.
  * `generate_batch(prompts, seed=s)` uses seed s + i for prompt i, so the three recurrent
    units can be compared on identical prompts and seeds.
  * Checkpoint after every epoch and resume (see Checkpoint.py).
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
from local_code.stage_4_code.Text_Utils import (BOS_INDEX, EOS_INDEX, PAD_INDEX, UNK_INDEX,
                                                detokenize, pad_sequences, tokenize)


class _SequenceDataset(Dataset):
    '''Returns (input indices, target indices) pairs: the sequence shifted by one position'''

    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        return list(sequence[:-1]), list(sequence[1:])


def _collate_batch(batch, pad_index):
    '''Pad the inputs with <pad>, the targets with the ignored index (-100)'''
    inputs = [item[0] for item in batch]
    targets = [[index if index != pad_index else -100 for index in item[1]] for item in batch]
    padded_inputs, _ = pad_sequences(inputs, pad_value=pad_index)
    padded_targets, _ = pad_sequences(targets, pad_value=-100)
    return padded_inputs, padded_targets


def baseline_metrics(train_sequences, eval_sequences, vocab_size, interpolation=0.7):
    '''
    Reference levels for the language model scores, computed with counts only:
    add-one unigram perplexity, interpolated bigram perplexity, and the accuracy of always
    predicting the most frequent word.  Sequences are full <bos> ... <eos> index lists.
    '''
    unigram = np.ones(int(vocab_size), dtype=np.float64)
    bigram = {}
    for sequence in train_sequences:
        for previous, current in zip(sequence[:-1], sequence[1:]):
            unigram[current] += 1
            row = bigram.setdefault(previous, {})
            row[current] = row.get(current, 0) + 1
    unigram[[PAD_INDEX, BOS_INDEX]] = 0.0
    unigram_probability = unigram / unigram.sum()
    row_total = {previous: float(sum(row.values())) for previous, row in bigram.items()}
    majority = int(np.argmax(unigram))

    loss_unigram, loss_bigram, count, majority_hits = 0.0, 0.0, 0, 0
    for sequence in eval_sequences:
        for previous, current in zip(sequence[:-1], sequence[1:]):
            if current == PAD_INDEX:
                continue
            p_unigram = unigram_probability[current]
            row = bigram.get(previous)
            p_bigram = (row.get(current, 0) / row_total[previous]) if row else 0.0
            loss_unigram -= np.log(p_unigram)
            loss_bigram -= np.log(interpolation * p_bigram + (1 - interpolation) * p_unigram)
            majority_hits += int(current == majority)
            count += 1
    count = max(count, 1)
    return {'unigram_perplexity': float(np.exp(loss_unigram / count)),
            'bigram_perplexity': float(np.exp(loss_bigram / count)),
            'majority_word_accuracy': majority_hits / float(count),
            'n_target_tokens': int(count)}


class Method_RNN_Generation(method, nn.Module):
    # ---- architecture --------------------------------------------------------------
    rnn_type = 'lstm'           # 'rnn' | 'gru' | 'lstm'
    embedding_dim = 128
    hidden_size = 256
    num_layers = 1
    dropout = 0.5               # on the embedded input and on the encoder output
    interlayer_dropout = 0.0    # between stacked recurrent layers
    lstm_forget_bias = 1.0
    tie_weights = True          # only possible when embedding_dim == hidden_size

    # ---- vocabulary (set by the script before the model is built) -------------------
    vocab_size = None
    pad_index = 0
    vocabulary = None

    # ---- optimisation (the values of Table 1) -------------------------------------------
    learning_rate = 3e-3
    weight_decay = 0.0
    batch_size = 64
    max_epoch = 30
    grad_clip = 5.0
    early_stop_patience = 6     # epochs without a better validation loss
    min_delta = 1e-4
    seed = 1
    seed_initialisation = True
    eval_mode_train_metrics = False
    verbose = True
    checkpoint_path = None
    train_seconds_total = 0.0

    # ---- sampling ----------------------------------------------------------------------
    sample_temperature = 0.8
    sample_top_k = 20
    sample_repetition_penalty = 1.0
    sample_max_new_tokens = 40

    # ---- recorded training process -------------------------------------------------
    history = None
    best_epoch = None

    def __init__(self, mName=None, mDescription=None, vocab_size=None):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        if vocab_size is not None:
            self.vocab_size = int(vocab_size)
        if self.vocab_size is None:
            raise ValueError('the vocabulary size must be set before the model is built')

        torch.manual_seed(int(self.seed))
        self.embedding = nn.Embedding(int(self.vocab_size), int(self.embedding_dim),
                                      padding_idx=int(self.pad_index))
        self.recurrent = Recurrent_Encoder(self.rnn_type, self.embedding_dim, self.hidden_size,
                                           num_layers=self.num_layers,
                                           dropout=self.interlayer_dropout,
                                           forget_bias=self.lstm_forget_bias)
        self.tie_weights = bool(self.tie_weights) and int(self.embedding_dim) == int(self.hidden_size)
        output_size = int(self.embedding_dim) if self.tie_weights else int(self.hidden_size)
        self.decoder = nn.Linear(output_size, int(self.vocab_size))
        if self.tie_weights:
            self.decoder.weight = self.embedding.weight

        # sum over the target tokens; the caller divides by the number of tokens
        self.sum_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction='sum')

        self.history = self._empty_history()
        self.device_request = None
        self._device = torch.device('cpu')
        self.device = None

    @staticmethod
    def _empty_history():
        return {'epoch': [], 'train_loss': [], 'train_perplexity': [],
                'val_loss': [], 'val_perplexity': [],
                'train_token_accuracy': [], 'val_token_accuracy': [],
                'train_loss_eval': [], 'epoch_time': []}

    def reset_parameters_with_seed(self):
        torch.manual_seed(int(self.seed))
        self.decoder.reset_parameters()          # first: with tied weights it shares the embedding
        self.recurrent.reset_parameters()
        self.embedding.reset_parameters()        # last: also zeroes the padding row again
        if self.tie_weights:
            self.decoder.weight = self.embedding.weight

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
    def forward(self, x, hidden=None):
        '''Logits of the next word for every position of the input sequence'''
        embedded = nn.functional.dropout(self.embedding(x), p=float(self.dropout),
                                         training=self.training)
        output, hidden = self.recurrent(embedded, state=hidden)
        output = nn.functional.dropout(output, p=float(self.dropout), training=self.training)
        return self.decoder(output), hidden

    # ------------------------------------------------------------------ evaluation
    def _batch_statistics(self, logits, targets):
        '''(sum of token losses, correct tokens, number of tokens) of one batch'''
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)
        mask = flat_targets != -100
        n_tokens = int(mask.sum().item())
        loss_sum = self.sum_loss(flat_logits, flat_targets)
        correct = int((flat_logits.argmax(dim=1)[mask] == flat_targets[mask]).sum().item())
        return loss_sum, correct, n_tokens

    def _evaluate_split(self, sequences):
        '''Token weighted loss, perplexity and next-word accuracy of a list of sequences'''
        if sequences is None or len(sequences) == 0:
            return float('nan'), float('nan'), float('nan')
        self.eval()
        loader = DataLoader(_SequenceDataset(sequences), batch_size=128, shuffle=False,
                            collate_fn=lambda batch: _collate_batch(batch, self.pad_index))
        total_loss, total_correct, total_tokens = 0.0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in loader:
                logits, _ = self.forward(batch_X.to(self.device))
                loss_sum, correct, n_tokens = self._batch_statistics(logits, batch_y.to(self.device))
                total_loss += loss_sum.item()
                total_correct += correct
                total_tokens += n_tokens
        mean_loss = total_loss / max(total_tokens, 1)
        return mean_loss, float(np.exp(mean_loss)), total_correct / max(total_tokens, 1)

    def score_texts(self, texts, max_length=64):
        '''Perplexity and next-word accuracy of raw strings'''
        sequences = []
        for text in texts:
            tokens = tokenize(text)[:max_length - 2]
            sequences.append([BOS_INDEX] + self.vocabulary.encode(tokens) + [EOS_INDEX])
        loss, perplexity, accuracy = self._evaluate_split(sequences)
        return {'loss': loss, 'perplexity': perplexity, 'token_accuracy': accuracy}

    # ------------------------------------------------------------------ training
    def _training_signature(self, n_train, n_val):
        config = self.config_summary()
        config.pop('device', None)
        return {'config': config, 'n_train': int(n_train), 'n_val': int(n_val)}

    def train_model(self, train_sequences, validation_sequences=None):
        '''
        Mini-batch training with Adam, gradient clipping and early stopping on the validation
        loss.  With `checkpoint_path` set, a checkpoint is written after every epoch and an
        existing checkpoint of the same configuration is resumed.
        '''
        checkpointer = None
        resumed = None
        if self.checkpoint_path:
            checkpointer = TrainingCheckpointer(
                self.checkpoint_path,
                self._training_signature(len(train_sequences),
                                         0 if validation_sequences is None
                                         else len(validation_sequences)))
            resumed = checkpointer.load()

        optimizer = torch.optim.Adam(self.parameters(), lr=float(self.learning_rate),
                                     weight_decay=float(self.weight_decay))
        loader = DataLoader(_SequenceDataset(train_sequences), batch_size=int(self.batch_size),
                            shuffle=True,
                            collate_fn=lambda batch: _collate_batch(batch, self.pad_index))

        best_val_loss = float('inf')
        best_state = None
        patience_count = 0
        patience_limit = int(self.early_stop_patience or 0)
        done_training = False
        start_epoch = 1
        elapsed_before = 0.0

        if resumed is not None:
            self.load_state_dict(resumed['model'])
            optimizer.load_state_dict(resumed['optimizer'])
            self.history = resumed['history']
            self.best_epoch = resumed['best_epoch']
            best_state = resumed['best_state']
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

        session_start = time.time()

        for epoch in range(start_epoch, int(self.max_epoch) + 1):
            if done_training:
                break
            epoch_start = time.time()
            nn.Module.train(self)
            total_loss, total_correct, total_tokens = 0.0, 0, 0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                logits, _ = self.forward(batch_X)
                loss_sum, correct, n_tokens = self._batch_statistics(logits, batch_y)
                loss = loss_sum / max(n_tokens, 1)

                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.parameters(), float(self.grad_clip))
                optimizer.step()

                total_loss += loss_sum.item()
                total_correct += correct
                total_tokens += n_tokens

            train_loss = total_loss / max(total_tokens, 1)           # train mode, dropout active
            val_loss, val_perplexity, val_accuracy = self._evaluate_split(validation_sequences)
            train_loss_eval = (self._evaluate_split(train_sequences)[0]
                               if self.eval_mode_train_metrics else float('nan'))

            self.history['epoch'].append(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['train_perplexity'].append(float(np.exp(train_loss)))
            self.history['train_token_accuracy'].append(total_correct / max(total_tokens, 1))
            self.history['train_loss_eval'].append(train_loss_eval)
            self.history['val_loss'].append(val_loss)
            self.history['val_perplexity'].append(val_perplexity)
            self.history['val_token_accuracy'].append(val_accuracy)
            self.history['epoch_time'].append(time.time() - epoch_start)

            if self.verbose:
                print('Epoch: ' + str(epoch) + '/' + str(self.max_epoch)
                      + ', train loss: ' + str(round(train_loss, 4))
                      + ', train perplexity: ' + str(round(float(np.exp(train_loss)), 2))
                      + ', validation loss: ' + str(round(val_loss, 4))
                      + ', validation perplexity: ' + str(round(float(val_perplexity), 2)),
                      flush=True)

            if validation_sequences is not None and patience_limit > 0:
                if val_loss < best_val_loss - float(self.min_delta):
                    best_val_loss = float(val_loss)
                    best_state = {key: value.detach().clone().cpu()
                                  for key, value in self.state_dict().items()}
                    self.best_epoch = int(epoch)
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= patience_limit:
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
                    'best_epoch': self.best_epoch, 'best_val_loss': best_val_loss,
                    'patience_count': patience_count,
                    'elapsed': elapsed_before + (time.time() - session_start),
                    'rng': capture_rng_state()})
            self.train_seconds_total = elapsed_before + (time.time() - session_start)
            if not done_training:
                STOP.check()

        self.train_seconds_total = elapsed_before + (time.time() - session_start)
        if best_state is not None:
            self.load_state_dict(best_state)
        elif validation_sequences is not None and self.history['val_loss']:
            self.best_epoch = int(np.argmin(self.history['val_loss'])) + 1

    def train(self, X=True, y=None, mode=None):
        if mode is not None:
            return nn.Module.train(self, bool(mode))
        if isinstance(X, bool):
            return nn.Module.train(self, X)
        raise TypeError('train() expects no data here, use train_model(train, validation)')

    # ------------------------------------------------------------------ generation
    def sampling_config(self, **overrides):
        config = {'temperature': float(self.sample_temperature),
                  'top_k': self.sample_top_k,
                  'repetition_penalty': float(self.sample_repetition_penalty),
                  'max_new_tokens': int(self.sample_max_new_tokens)}
        config.update({key: value for key, value in overrides.items() if value is not None})
        return config

    def _apply_repetition_penalty(self, logits, previous_ids, penalty):
        if not penalty or penalty <= 1.0 or not previous_ids:
            return logits
        unique = torch.tensor(sorted(set(previous_ids)), device=logits.device)
        values = logits[0, unique]
        values = torch.where(values > 0, values / float(penalty), values * float(penalty))
        logits = logits.clone()
        logits[0, unique] = values
        return logits

    def _sample(self, logits, temperature, top_k, generator):
        '''Turn one score vector into one sampled word index'''
        logits = logits / max(float(temperature), 1e-6)
        if top_k is not None and 0 < int(top_k) < logits.size(-1):
            values, indices = torch.topk(logits, int(top_k), dim=-1)
            filtered = torch.full_like(logits, float('-inf'))
            filtered.scatter_(1, indices, values)
            logits = filtered
        probabilities = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probabilities, num_samples=1, generator=generator).item())

    @torch.no_grad()
    def generate(self, prompt='', max_new_tokens=None, temperature=None, top_k=None,
                 repetition_penalty=None, seed=None, allow_unk=False):
        '''
        Continue a prompt (a string, or a list of tokens) word by word.

        Returns a dictionary with the prompt, the prompt tokens, the full text, the written
        continuation, its tokens, `n_tokens` (words written, without <eos>), `finished`
        (<eos> was sampled before the length cap) and `n_oov_prompt` (prompt words that are
        not in the vocabulary).
        '''
        if self.vocabulary is None:
            raise ValueError('a vocabulary is needed to generate text')
        settings = self.sampling_config(max_new_tokens=max_new_tokens, temperature=temperature,
                                        repetition_penalty=repetition_penalty)
        top_k = self.sample_top_k if top_k is None else (top_k if top_k > 0 else None)
        self.eval()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed))

        prompt_tokens = list(prompt) if isinstance(prompt, (list, tuple)) else tokenize(prompt)
        prompt_ids = self.vocabulary.encode(prompt_tokens)
        n_oov = sum(1 for index in prompt_ids if index == UNK_INDEX)

        forbidden = [PAD_INDEX, BOS_INDEX] + ([] if allow_unk else [UNK_INDEX])
        x = torch.tensor([[BOS_INDEX] + prompt_ids], dtype=torch.int64, device=self.device)
        logits, hidden = self.forward(x)

        generated_ids, finished = [], False
        for _ in range(int(settings['max_new_tokens'])):
            step_logits = self._apply_repetition_penalty(
                logits[:, -1], prompt_ids + generated_ids, settings['repetition_penalty'])
            step_logits = step_logits.clone()
            step_logits[:, forbidden] = float('-inf')
            next_id = self._sample(step_logits, settings['temperature'], top_k, generator)
            if next_id == EOS_INDEX:
                finished = True
                break
            generated_ids.append(next_id)
            step_input = torch.tensor([[next_id]], dtype=torch.int64, device=self.device)
            logits, hidden = self.forward(step_input, hidden)

        tokens = self.vocabulary.decode(generated_ids)
        continuation = detokenize(tokens)
        return {'prompt': prompt if isinstance(prompt, str) else detokenize(prompt_tokens),
                'prompt_tokens': prompt_tokens,
                'continuation': continuation,
                'text': detokenize(prompt_tokens + tokens),
                'tokens': tokens,
                'n_tokens': len(tokens),
                'finished': bool(finished),
                'n_oov_prompt': int(n_oov),
                'seed': seed}

    def generate_batch(self, prompts, seed=None, **kwargs):
        '''One sample per prompt; prompt i uses seed + i, so units can share prompts and seeds'''
        return [self.generate(prompt, seed=None if seed is None else int(seed) + index, **kwargs)
                for index, prompt in enumerate(prompts)]

    # ------------------------------------------------------------------ reporting
    def config_summary(self):
        return {'task': 'text generation',
                'rnn_type': check_rnn_type(self.rnn_type),
                'embedding_dim': int(self.embedding_dim),
                'hidden_size': int(self.hidden_size),
                'num_layers': int(self.num_layers),
                'dropout': float(self.dropout),
                'interlayer_dropout': float(self.interlayer_dropout),
                'lstm_forget_bias': self.lstm_forget_bias,
                'tie_weights': bool(self.tie_weights),
                'vocab_size': int(self.vocab_size),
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
        train_sequences = self.data['train']['X']
        validation_sequences = (self.data.get('validation') or self.data['test'])['X']

        print('--start training...')
        self.train_model(train_sequences, validation_sequences)
        self.method_training_time = self.train_seconds_total

        print('--start evaluating...')
        test_start_time = time.time()
        loss, perplexity, accuracy = self._evaluate_split(validation_sequences)
        metrics = {'loss': loss, 'perplexity': perplexity, 'token_accuracy': accuracy}
        metrics.update(baseline_metrics(train_sequences, validation_sequences, self.vocab_size))
        self.method_testing_time = time.time() - test_start_time
        print('training time: ' + str(round(self.method_training_time, 2)) + 's')
        print('validation perplexity: ' + str(round(metrics['perplexity'], 2)))

        epoch_times = self.history['epoch_time']
        return {'history': self.history,
                'config': self.config_summary(),
                'training_time': self.method_training_time,
                'testing_time': self.method_testing_time,
                'time_per_epoch': float(np.mean(epoch_times)) if epoch_times else float('nan'),
                'best_epoch': self.best_epoch,
                'n_epochs_run': len(self.history['epoch']),
                'validation_metrics': metrics,
                'sampling_config': self.sampling_config()}