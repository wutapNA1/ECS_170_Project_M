'''
Concrete dataset class that loads the Stage 4 joke data set used for text generation.

The archive is one CSV file (`text_generation/data`) with two columns, `ID` and `Joke`; every
row is one single-line joke.  The jokes are split into 90% training and 10% validation jokes
with a fixed seed.  The validation jokes drive early stopping, the checkpoint choice and the
reported perplexity, so there is NO independent test split (say so in the report).

Changes with respect to the first version:

  * Exact duplicate jokes (same token sequence) are removed before the split
    (`deduplicate=True`), so a joke cannot sit in both splits.  The number removed is in
    `statistics['n_duplicates_removed']`.
  * The vocabulary is built from the TRAINING jokes only.  Words that occur only in
    validation jokes become <unk>, as in the classifier; the share of such validation tokens
    is in `statistics['validation_unk_percent']`.
  * The corpus statistics are given for all jokes and for the training split separately.
  * The cache key contains the tokenizer version, the split seed and ratio, so a changed
    split can never reuse an old cache.
  * A "three-word prompt" is the first THREE TOKENS of a joke (`prompt_length`), rendered with
    `detokenize`, so the model, the evaluator and the report use the same definition.
  * Example prompts are taken from the VALIDATION jokes (`prompt_examples`); prompts from
    training jokes are in `train_prompt_examples` and must be labelled as such.
  * The data folder can be set with the environment variable STAGE4_GENERATION_PATH.
'''

import csv
import os
import pickle
import random

import numpy as np

from local_code.base_class.dataset import dataset
from local_code.stage_4_code.Checkpoint import atomic_write_pickle
from local_code.stage_4_code.Text_Utils import (BOS_INDEX, EOS_INDEX, TOKENIZER_VERSION,
                                                Vocabulary, detokenize, tokenize)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Dataset_Loader_Generation(dataset):
    dataset_name = 'Short Jokes'
    dataset_description = '1,622 one-line jokes, used as a word level text generation corpus'
    dataset_source_folder_path = os.environ.get(
        'STAGE4_GENERATION_PATH', r'D:/dl/Compressed/stage_4_dataa/text_generation')
    dataset_source_file_name = 'data'

    # ---- tokenisation settings -----------------------------------------------------
    max_length = 64          # tokens per joke, including <bos> and <eos>
    min_freq = 1
    max_vocab_size = None
    deduplicate = True
    validation_ratio = 0.1
    split_seed = 1
    prompt_length = 3
    n_prompt_examples = 5
    use_cache = True
    cache_folder = os.path.join(_PROJECT_ROOT, 'result', 'stage_4_result', 'cache')
    cache_file_stem = 'jokes_tokens'

    # prompts that are not the opening of any joke of the corpus
    invented_prompts = ['my cat thinks', 'the moon said']

    def __init__(self, dName=None, dDescription=None):
        dataset.__init__(self, dName, dDescription)
        if not getattr(self, 'dataset_name', None):
            self.dataset_name = 'Stage 4 text generation (jokes)'
        description = '1622 short jokes, one language modelling sample each'
        if not getattr(self, 'dataset_descrition', None):
            self.dataset_descrition = description
        if not getattr(self, 'dataset_description', None):
            self.dataset_description = description
        self.vocabulary = None
        self.statistics = {}
        self.prompt_examples = []
        self.train_prompt_examples = []

    def _cache_path(self):
        name = (self.cache_file_stem + '_v' + str(TOKENIZER_VERSION) + '_len' + str(self.max_length)
                + '_dedup' + str(int(bool(self.deduplicate))) + '_seed' + str(self.split_seed)
                + '_ratio' + str(self.validation_ratio) + '.pkl')
        return os.path.join(self.cache_folder, name)

    def _read_jokes(self):
        path = os.path.join(self.dataset_source_folder_path, self.dataset_source_file_name)
        jokes = []
        with open(path, 'r', encoding='utf-8', errors='ignore', newline='') as file:
            for row in csv.DictReader(file):
                joke = (row.get('Joke') or '').strip()
                if joke:
                    jokes.append(joke)
        return jokes

    def _build_state(self):
        jokes = self._read_jokes()
        n_read = len(jokes)
        token_lists = [tokenize(joke)[:self.max_length - 2] for joke in jokes]
        keep = list(range(len(jokes)))
        if self.deduplicate:
            seen, keep = set(), []
            for index, tokens in enumerate(token_lists):
                key = tuple(tokens)
                if key not in seen:
                    seen.add(key)
                    keep.append(index)
        jokes = [jokes[index] for index in keep]
        token_lists = [token_lists[index] for index in keep]

        indices = list(range(len(jokes)))
        random.Random(self.split_seed).shuffle(indices)
        n_validation = int(round(len(jokes) * self.validation_ratio))
        return {'jokes': jokes, 'tokens': token_lists, 'n_read': n_read,
                'validation_index': sorted(indices[:n_validation]),
                'train_index': sorted(indices[n_validation:])}

    def load(self):
        if getattr(self, 'data', None) is not None:
            return self.data
        print('loading the joke data set from ' + self.dataset_source_folder_path + ' ...')
        state = None
        if self.use_cache and os.path.exists(self._cache_path()):
            try:
                with open(self._cache_path(), 'rb') as file:
                    state = pickle.load(file)
                print('  loaded the cached tokens from ' + self._cache_path())
            except Exception as error:
                print('  cache unreadable (' + repr(error) + '), rebuilding')
                state = None
        if state is None:
            state = self._build_state()
            print('  read ' + str(state['n_read']) + ' jokes, kept ' + str(len(state['jokes'])))
            if self.use_cache:
                atomic_write_pickle(self._cache_path(), state, keep_backup=False)

        jokes, token_lists = state['jokes'], state['tokens']
        train_index, validation_index = state['train_index'], state['validation_index']

        # the vocabulary sees the training jokes only
        self.vocabulary = Vocabulary(min_freq=self.min_freq, max_size=self.max_vocab_size)
        self.vocabulary.build([token_lists[index] for index in train_index])
        print('  vocabulary size (with 4 special tokens): ' + str(len(self.vocabulary)))

        def sequence(index):
            return [BOS_INDEX] + self.vocabulary.encode(token_lists[index]) + [EOS_INDEX]

        def split(indices):
            return {'X': [sequence(index) for index in indices],
                    'text': [jokes[index] for index in indices],
                    'tokens': [token_lists[index] for index in indices]}

        self.data = {'train': split(train_index), 'test': split(validation_index)}
        self.data['validation'] = self.data['test']        # same split, clearer name

        all_lengths = np.asarray([len(tokens) for tokens in token_lists])
        train_lengths = np.asarray([len(tokens) for tokens in self.data['train']['tokens']])
        validation_tokens = [token for tokens in self.data['test']['tokens'] for token in tokens]
        n_unknown = self.vocabulary.count_unknown(validation_tokens)
        self.statistics = {
            'n_read': int(state['n_read']),
            'n_jokes': int(len(jokes)),
            'n_duplicates_removed': int(state['n_read'] - len(jokes)),
            'n_train': int(len(train_index)),
            'n_validation': int(len(validation_index)),
            'vocab_size_with_special_tokens': int(len(self.vocabulary)),
            'mean_tokens_all_jokes': float(all_lengths.mean()),
            'max_tokens_all_jokes': int(all_lengths.max()),
            'mean_tokens_train_jokes': float(train_lengths.mean()),
            'max_tokens_train_jokes': int(train_lengths.max()),
            'validation_unk_percent': float(100.0 * n_unknown / max(len(validation_tokens), 1)),
        }

        rng = random.Random(self.split_seed + 1)
        picks = list(range(len(validation_index)))
        rng.shuffle(picks)
        self.prompt_examples = [self.make_prompt(self.data['test']['tokens'][index])
                                for index in picks[:self.n_prompt_examples]]
        picks = list(range(len(train_index)))
        rng.shuffle(picks)
        self.train_prompt_examples = [self.make_prompt(self.data['train']['tokens'][index])
                                      for index in picks[:self.n_prompt_examples]]
        return self.data

    # ------------------------------------------------------------------ prompts
    def make_prompt(self, tokens):
        '''The first `prompt_length` tokens of a joke, as a string'''
        return detokenize(tokens[:self.prompt_length])

    def encode_prompt(self, prompt):
        '''Turn a raw prompt string into the list of indices the model is conditioned on'''
        return self.vocabulary.encode(tokenize(prompt))

    def evaluation_prompts(self, n=100):
        '''The first `n` validation jokes as three-token prompts (the same for every model)'''
        return [self.make_prompt(tokens) for tokens in self.data['test']['tokens'][:n]]

    def print_dataset_information(self):
        dataset.print_dataset_information(self)
        print('dataset statistics:')
        for key in sorted(self.statistics):
            print('  ' + str(key) + ': ' + str(self.statistics[key]))