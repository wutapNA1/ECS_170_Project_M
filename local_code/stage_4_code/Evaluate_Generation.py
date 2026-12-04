'''
Concrete Evaluate class for the text generation task of Stage 4-4.

A language model is judged on two things:

  * how well it models unseen text: validation perplexity and next-word accuracy (computed by
    the method class, together with unigram / bigram baselines), and
  * how good the text it writes is.  The generated jokes are compared with the training corpus.

All text comparisons work on TOKEN SEQUENCES (`Text_Utils.tokenize`), on both sides, so
characters that the tokenizer deletes (quotes, brackets, ...) can no longer make a perfect copy
look different from the original.

Metrics (the first four use the full joke = prompt + continuation, content tokens only, i.e.
without punctuation tokens):

  exact_match_rate           : the joke is a training joke, token for token,
  nearest_jaccard / lcs      : best word-set Jaccard and LCS ratio LCS / max(length) against any
                               training joke,
  copied_ngram_rate_n        : share of continuations that contain an n-gram (n = 3, 4, 5, 8) of a
                               training joke; longest_copied_span_mean is the mean length of the
                               longest run of consecutive tokens found in one training joke,
  distinct_1 / distinct_2    : pooled over all samples (N is reported),
  repeat_bigram_rate         : mean share of repeated bigrams INSIDE one joke,
  finished_rate / empty_rate : <eos> sampled before the length cap / nothing written,
  reference metrics          : for prompts that are the opening of training jokes, the best
                               LCS-F1 (ROUGE-L F1) and LCS ratio of the continuation against the
                               remainder of any training joke with the same opening, and the rate
                               at which the full joke equals such a joke.

Reference levels for the overlap numbers are computed for the validation jokes (real jokes the
model never saw) and for random word sequences with the same lengths; without them a score
such as 0.4 cannot be interpreted.  `positive_control` feeds training jokes in as samples and
must return 1.0 for the exact match, the nearest scores and the copied n-gram rates.
'''

import random

import numpy as np

from local_code.base_class.evaluate import evaluate
from local_code.stage_4_code.Text_Utils import PUNCTUATION, tokenize

NGRAM_SIZES = (3, 4, 5, 8)
MAX_SPAN = 12


def _content(tokens):
    return [token for token in tokens if token not in PUNCTUATION]


def _jaccard(first, second):
    first, second = set(first), set(second)
    if not first or not second:
        return 0.0
    return len(first & second) / float(len(first | second))


def _lcs_length(first, second):
    '''Length of the longest common subsequence of two token lists'''
    if not first or not second:
        return 0
    previous = [0] * (len(second) + 1)
    for token in first:
        current = [0]
        for index, other in enumerate(second, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def _lcs_ratio(first, second):
    if not first or not second:
        return 0.0
    return _lcs_length(first, second) / float(max(len(first), len(second)))


def _lcs_f1(prediction, reference):
    '''ROUGE-L F1 = 2 L / (|prediction| + |reference|)'''
    if not prediction or not reference:
        return 0.0
    common = _lcs_length(prediction, reference)
    return 2.0 * common / float(len(prediction) + len(reference))


def _ngram_sets(token_lists, max_n=MAX_SPAN):
    sets = {n: set() for n in range(1, max_n + 1)}
    for tokens in token_lists:
        for n in range(1, max_n + 1):
            for start in range(len(tokens) - n + 1):
                sets[n].add(tuple(tokens[start:start + n]))
    return sets


def _longest_copied_span(tokens, ngram_sets, max_n=MAX_SPAN):
    best = 0
    for n in range(1, min(max_n, len(tokens)) + 1):
        if any(tuple(tokens[start:start + n]) in ngram_sets[n]
               for start in range(len(tokens) - n + 1)):
            best = n
        else:
            break
    return best


def _has_ngram(tokens, n, ngram_sets):
    return any(tuple(tokens[start:start + n]) in ngram_sets[n]
               for start in range(len(tokens) - n + 1))


def _distinct_n(token_lists, n):
    total, unique = 0, set()
    for tokens in token_lists:
        for start in range(len(tokens) - n + 1):
            unique.add(tuple(tokens[start:start + n]))
            total += 1
    return len(unique) / float(total) if total else 0.0


def _repeat_bigram_rate(token_lists):
    rates = []
    for tokens in token_lists:
        bigrams = [tuple(tokens[start:start + 2]) for start in range(len(tokens) - 1)]
        if len(bigrams) >= 2:
            rates.append(1.0 - len(set(bigrams)) / float(len(bigrams)))
    return float(np.mean(rates)) if rates else float('nan')


def _nearest(tokens, references):
    '''Best Jaccard and best LCS ratio of `tokens` against a list of token lists'''
    if not tokens or not references:
        return 0.0, 0.0
    best_jaccard = max(_jaccard(tokens, reference) for reference in references)
    best_lcs = max(_lcs_ratio(tokens, reference) for reference in references)
    return best_jaccard, best_lcs


def _full_tokens(sample):
    prompt_tokens = list(sample.get('prompt_tokens') or tokenize(sample.get('prompt', '')))
    if sample.get('tokens') is not None:
        continuation = list(sample['tokens'])
    else:
        continuation = tokenize(sample.get('continuation', ''))
    return prompt_tokens, continuation


class Evaluate_Generation(evaluate):
    data = None
    max_reference_samples = 100      # cap for the (slow) reference level computations

    def evaluate(self):
        print('evaluating the generated text...')
        samples = self.data.get('samples', [])
        train_texts = self.data.get('train_texts', [])
        validation_texts = self.data.get('validation_texts', [])
        validation_metrics = self.data.get('validation_metrics', {})
        max_new_tokens = int(self.data.get('max_new_tokens', 0))
        seed = int(self.data.get('seed', 1))

        train_tokens = [tokenize(text) for text in train_texts]
        train_content = [_content(tokens) for tokens in train_tokens]
        train_set = {tuple(tokens) for tokens in train_tokens}
        ngram_sets = _ngram_sets(train_tokens)

        prompts, continuations, fulls = [], [], []
        for sample in samples:
            prompt_tokens, continuation = _full_tokens(sample)
            prompts.append(prompt_tokens)
            continuations.append(continuation)
            fulls.append(prompt_tokens + continuation)

        n = len(samples)
        non_empty = [index for index in range(n) if continuations[index]]
        exact_matches = sum(1 for index in range(n) if tuple(fulls[index]) in train_set)

        nearest = [_nearest(_content(fulls[index]), train_content) for index in non_empty]
        nearest_jaccard = [pair[0] for pair in nearest]
        nearest_lcs = [pair[1] for pair in nearest]

        longest = [_longest_copied_span(continuations[index], ngram_sets) for index in non_empty]
        copied = {size: sum(1 for index in non_empty
                            if _has_ngram(continuations[index], size, ngram_sets))
                  for size in NGRAM_SIZES}

        if samples and 'finished' in samples[0]:
            finished = sum(1 for sample in samples if sample.get('finished'))
        else:
            finished = sum(1 for sample in samples
                           if 0 < int(sample.get('n_tokens', 0)) < max_new_tokens)

        # reference metrics: prompts that are the opening of training jokes
        reference_f1, reference_lcs, reference_exact, n_reference = [], [], 0, 0
        for prompt, continuation, full in zip(prompts, continuations, fulls):
            if not prompt:
                continue
            tails = [tokens[len(prompt):] for tokens in train_tokens
                     if tokens[:len(prompt)] == prompt and len(tokens) > len(prompt)]
            if not tails:
                continue
            n_reference += 1
            reference_f1.append(max(_lcs_f1(continuation, tail) for tail in tails))
            reference_lcs.append(max(_lcs_ratio(continuation, tail) for tail in tails))
            reference_exact += int(any(continuation == tail for tail in tails))

        metrics = {
            'perplexity': float(validation_metrics.get('perplexity', float('nan'))),
            'token_accuracy': float(validation_metrics.get('token_accuracy', float('nan'))),
            'unigram_perplexity': float(validation_metrics.get('unigram_perplexity', float('nan'))),
            'bigram_perplexity': float(validation_metrics.get('bigram_perplexity', float('nan'))),
            'majority_word_accuracy': float(validation_metrics.get('majority_word_accuracy',
                                                                   float('nan'))),
            'n_samples': int(n),
            'n_non_empty': int(len(non_empty)),
            'mean_generated_tokens': float(np.mean([len(c) for c in continuations])) if n else 0.0,
            'finished_rate': finished / float(n) if n else 0.0,
            'empty_rate': 1.0 - len(non_empty) / float(n) if n else 0.0,
            'exact_match_rate': exact_matches / float(n) if n else 0.0,
            'nearest_jaccard_mean': float(np.mean(nearest_jaccard)) if nearest_jaccard else 0.0,
            'nearest_lcs_mean': float(np.mean(nearest_lcs)) if nearest_lcs else 0.0,
            'longest_copied_span_mean': float(np.mean(longest)) if longest else 0.0,
            'distinct_1': _distinct_n(continuations, 1),
            'distinct_2': _distinct_n(continuations, 2),
            'repeat_bigram_rate': _repeat_bigram_rate(continuations),
            'prompt_reference_f1': float(np.mean(reference_f1)) if reference_f1 else float('nan'),
            'prompt_reference_lcs': float(np.mean(reference_lcs)) if reference_lcs else float('nan'),
            'prompt_reference_exact': (reference_exact / float(n_reference)
                                       if n_reference else float('nan')),
            'n_prompt_reference': int(n_reference),
        }
        for size in NGRAM_SIZES:
            metrics['copied_ngram_rate_' + str(size)] = (copied[size] / float(len(non_empty))
                                                         if non_empty else 0.0)

        metrics.update(self._reference_levels(validation_texts, train_content, continuations,
                                              fulls, train_tokens, seed))
        return metrics

    # ------------------------------------------------------------------ reference levels
    def _reference_levels(self, validation_texts, train_content, continuations, fulls,
                          train_tokens, seed):
        '''Overlap of real unseen jokes and of random word strings, for calibration'''
        levels = {}
        limit = self.max_reference_samples
        if validation_texts:
            pairs = [_nearest(_content(tokenize(text)), train_content)
                     for text in validation_texts[:limit]]
            levels['validation_jokes_nearest_jaccard'] = float(np.mean([p[0] for p in pairs]))
            levels['validation_jokes_nearest_lcs'] = float(np.mean([p[1] for p in pairs]))
        vocabulary = [token for tokens in train_tokens for token in tokens]
        lengths = [len(_content(full)) for full in fulls if full][:limit]
        if vocabulary and lengths:
            rng = random.Random(seed)
            pairs = [_nearest([token for token in rng.choices(vocabulary, k=length)
                               if token not in PUNCTUATION], train_content)
                     for length in lengths]
            levels['random_words_nearest_jaccard'] = float(np.mean([p[0] for p in pairs]))
            levels['random_words_nearest_lcs'] = float(np.mean([p[1] for p in pairs]))
        return levels

    # ------------------------------------------------------------------ control
    def positive_control(self, train_texts, n=20):
        '''
        Feed training jokes in as if the model had written them.  A correct evaluator returns
        1.0 for exact match, nearest scores and the copied n-gram rates (jokes with at least 8
        content tokens), otherwise the metric code is broken.
        '''
        samples = []
        for text in train_texts[:n]:
            tokens = tokenize(text)
            samples.append({'prompt_tokens': tokens[:3], 'tokens': tokens[3:], 'finished': True,
                            'n_tokens': max(len(tokens) - 3, 0)})
        previous = self.data
        self.data = {'samples': samples, 'train_texts': train_texts, 'max_new_tokens': 40}
        try:
            return self.evaluate()
        finally:
            self.data = previous

    def print_metrics(self, metrics, title='generation result'):
        print('************ ' + str(title) + ' ************')
        for key in metrics:
            value = metrics[key]
            print(str(key).ljust(32) + ': '
                  + (str(round(value, 4)) if isinstance(value, float) else str(value)))