'''
Concrete dataset class that loads the Stage 4 IMDb movie review sentiment data set.

The archive contains 25,000 training and 25,000 testing reviews; every split has a `pos`
and a `neg` folder with one text file per review, named `<id>_<rating>.txt` (neg: rating <= 4,
pos: rating >= 7).  At most 30 reviews per movie are kept and the training and testing sets
contain DISJOINT movies.

Changes with respect to the first version:

  * The vocabulary is built from the training reviews only, AFTER the validation reviews have
    been taken out, so no validation word can enter it.
  * The validation split is grouped by movie when the archive contains the url lists
    (`train/urls_pos.txt`, `train/urls_neg.txt`; line i belongs to review id i).  Reviews of the
    same movie are correlated, and a random split would leak movie specific words into the
    validation set.  Without the url lists the split is a stratified random split and
    `validation_is_movie_disjoint` is False (say so in the report).
  * The number of truncated reviews is counted on the untruncated length (`full_length`).
  * The cache stores the tokens, keyed by the tokenizer version and the cleaning options, so a
    changed tokenizer can never reuse an old cache.
  * Optional cleaning ablation: `remove_stopwords` / `remove_punctuation` (negations are kept).
  * The data folder can be set with the environment variable STAGE4_CLASSIFICATION_PATH.
'''

import os
import pickle
import random
import re

import numpy as np

from local_code.base_class.dataset import dataset
from local_code.stage_4_code.Checkpoint import atomic_write_pickle
from local_code.stage_4_code.Text_Utils import TOKENIZER_VERSION, Vocabulary, tokenize

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MOVIE_PATTERN = re.compile(r'(tt\d+)')


class Dataset_Loader_Classification(dataset):
    dataset_name = 'IMDb Movie Review Sentiment'
    dataset_description = ('25,000 training and 25,000 testing movie reviews, labelled with '
                           'their binary sentiment polarity')
    dataset_source_folder_path = os.environ.get(
        'STAGE4_CLASSIFICATION_PATH', r'D:/dl/Compressed/stage_4_dataa/text_classification')
    dataset_source_file_name = ''

    # ---- tokenisation settings -----------------------------------------------------
    max_length = 300
    min_freq = 2
    max_vocab_size = 30000          # includes the four special tokens
    remove_stopwords = False
    remove_punctuation = False

    # ---- validation split ----------------------------------------------------------
    validation_ratio = 0.1
    split_seed = 1
    group_validation_by_movie = True

    use_cache = True
    cache_folder = os.path.join(_PROJECT_ROOT, 'result', 'stage_4_result', 'cache')
    cache_file_stem = 'imdb_tokens'

    label_names = ['neg', 'pos']

    def __init__(self, dName=None, dDescription=None):
        dataset.__init__(self, dName, dDescription)
        if not getattr(self, 'dataset_name', None):
            self.dataset_name = 'Stage 4 text classification (IMDb reviews)'
        description = '25000 training and 25000 testing movie reviews, binary sentiment'
        if not getattr(self, 'dataset_descrition', None):
            self.dataset_descrition = description
        if not getattr(self, 'dataset_description', None):
            self.dataset_description = description
        self.vocabulary = None
        self.statistics = {}
        self.train_indices = None
        self.validation_indices = None
        self.validation_is_movie_disjoint = False

    # ------------------------------------------------------------------ reading
    @staticmethod
    def _id_and_rating(file_name):
        match = re.match(r'(\d+)_(\d+)\.txt$', file_name)
        return (int(match.group(1)), int(match.group(2))) if match else (-1, -1)

    def _read_movie_urls(self, split, label_name):
        '''Movie id of every review id of one class, or None when the url list is missing'''
        path = os.path.join(self.dataset_source_folder_path, split, 'urls_' + label_name + '.txt')
        if not os.path.exists(path):
            return None
        movies = []
        with open(path, 'r', encoding='utf-8', errors='ignore') as file:
            for line in file:
                match = _MOVIE_PATTERN.search(line)
                movies.append(match.group(1) if match else line.strip())
        return movies

    def _read_split(self, split):
        '''Read one split: truncated token lists, labels, ratings, untruncated lengths, movies'''
        tokens_out, labels, ratings, full_lengths, movies = [], [], [], [], []
        have_movies = True
        for label_index, label_name in enumerate(self.label_names):
            folder = os.path.join(self.dataset_source_folder_path, split, label_name)
            urls = self._read_movie_urls(split, label_name) if split == 'train' else None
            file_names = sorted([name for name in os.listdir(folder) if name.endswith('.txt')],
                                key=lambda name: self._id_and_rating(name)[0])
            for file_name in file_names:
                review_id, rating = self._id_and_rating(file_name)
                with open(os.path.join(folder, file_name), 'r', encoding='utf-8',
                          errors='ignore') as file:
                    raw_text = file.read()
                tokens = tokenize(raw_text, remove_stopwords=self.remove_stopwords,
                                  remove_punctuation=self.remove_punctuation)
                full_lengths.append(len(tokens))
                tokens_out.append(tokens[:self.max_length])
                labels.append(label_index)
                ratings.append(rating)
                if urls is not None and 0 <= review_id < len(urls):
                    movies.append(urls[review_id])
                else:
                    have_movies = False
                    movies.append(None)
        return {'tokens': tokens_out,
                'y': np.asarray(labels, dtype=np.int64),
                'rating': np.asarray(ratings, dtype=np.int64),
                'full_length': np.asarray(full_lengths, dtype=np.int64),
                'movie': movies if have_movies else None}

    # ------------------------------------------------------------------ cache
    def _cache_path(self):
        file_name = (self.cache_file_stem + '_v' + str(TOKENIZER_VERSION)
                     + '_len' + str(self.max_length)
                     + '_stop' + str(int(bool(self.remove_stopwords)))
                     + '_punct' + str(int(bool(self.remove_punctuation))) + '.pkl')
        return os.path.join(self.cache_folder, file_name)

    def _load_cache(self):
        path = self._cache_path()
        if not self.use_cache or not os.path.exists(path):
            return None
        try:
            with open(path, 'rb') as file:
                state = pickle.load(file)
            print('  loaded the cached tokens from ' + path)
            return state
        except Exception as error:
            print('  cache unreadable (' + repr(error) + '), rebuilding')
            return None

    def _save_cache(self, state):
        if self.use_cache:
            atomic_write_pickle(self._cache_path(), state, keep_backup=False)
            print('  cached the tokens in ' + self._cache_path())

    # ------------------------------------------------------------------ validation split
    def _make_split(self, labels, movies):
        '''Return (training indices, validation indices, validation is movie disjoint)'''
        n_total = len(labels)
        n_validation = int(round(n_total * self.validation_ratio))
        rng = random.Random(self.split_seed)

        if self.group_validation_by_movie and movies is not None:
            groups = {}
            for index, movie in enumerate(movies):
                groups.setdefault(movie, []).append(index)
            keys = sorted(groups)
            rng.shuffle(keys)
            validation = []
            for key in keys:
                if len(validation) >= n_validation:
                    break
                validation.extend(groups[key])
            disjoint = True
        else:
            validation = []
            for label in sorted(set(int(label) for label in labels)):
                members = [index for index in range(n_total) if int(labels[index]) == label]
                rng.shuffle(members)
                validation.extend(members[:int(round(len(members) * self.validation_ratio))])
            disjoint = False
        chosen = set(validation)
        training = [index for index in range(n_total) if index not in chosen]
        return (np.asarray(training, dtype=np.int64),
                np.asarray(sorted(validation), dtype=np.int64), disjoint)

    # ------------------------------------------------------------------ loading
    def load(self):
        if getattr(self, 'data', None) is not None:
            return self.data
        print('loading the IMDb sentiment data set from ' + self.dataset_source_folder_path + ' ...')
        state = self._load_cache()
        if state is None:
            state = {'train': self._read_split('train'), 'test': self._read_split('test')}
            print('  read ' + str(len(state['train']['tokens'])) + ' training and '
                  + str(len(state['test']['tokens'])) + ' testing reviews')
            self._save_cache(state)

        train, test = state['train'], state['test']
        self.train_indices, self.validation_indices, self.validation_is_movie_disjoint = \
            self._make_split(train['y'], train['movie'])
        if not self.validation_is_movie_disjoint:
            print('  WARNING: no url lists found (or grouping switched off), the validation '
                  'split is a stratified random split and is NOT movie disjoint')

        # the vocabulary only sees the reviews that are really used for training
        self.vocabulary = Vocabulary(min_freq=self.min_freq, max_size=self.max_vocab_size)
        self.vocabulary.build([train['tokens'][int(index)] for index in self.train_indices])
        print('  vocabulary size: ' + str(len(self.vocabulary)))

        def encode(split):
            return {'X': [self.vocabulary.encode(tokens) for tokens in split['tokens']],
                    'y': split['y'], 'rating': split['rating'],
                    'length': np.asarray([len(tokens) for tokens in split['tokens']],
                                         dtype=np.int64),
                    'full_length': split['full_length']}

        self.data = {'train': encode(train), 'test': encode(test)}
        self._compute_statistics(train, test)
        return self.data

    def _compute_statistics(self, train, test):
        '''Numbers quoted in the data set description of the report'''
        y_train = self.data['train']['y']
        full_train = self.data['train']['full_length']
        full_test = self.data['test']['full_length']
        validation_y = y_train[self.validation_indices]
        n_test_tokens = int(sum(len(tokens) for tokens in test['tokens']))
        n_test_unknown = int(sum(self.vocabulary.count_unknown(tokens) for tokens in test['tokens']))
        self.statistics = {
            'n_train_total': int(len(y_train)),
            'n_train_used': int(len(self.train_indices)),
            'n_validation': int(len(self.validation_indices)),
            'n_test': int(len(self.data['test']['y'])),
            'validation_negative': int((validation_y == 0).sum()),
            'validation_positive': int((validation_y == 1).sum()),
            'validation_is_movie_disjoint': bool(self.validation_is_movie_disjoint),
            'n_test_neg': int((self.data['test']['y'] == 0).sum()),
            'n_test_pos': int((self.data['test']['y'] == 1).sum()),
            'vocab_size_with_special_tokens': int(len(self.vocabulary)),
            'mean_full_length_train': float(full_train.mean()),
            'median_full_length_train': float(np.median(full_train)),
            'mean_full_length_test': float(full_test.mean()),
            'percent_truncated_train': float(100.0 * (full_train > self.max_length).mean()),
            'percent_truncated_test': float(100.0 * (full_test > self.max_length).mean()),
            'test_unknown_token_percent': float(100.0 * n_test_unknown / max(n_test_tokens, 1)),
            'remove_stopwords': bool(self.remove_stopwords),
            'remove_punctuation': bool(self.remove_punctuation),
        }

    # ------------------------------------------------------------------ helpers
    def split_train_validation(self, validation_ratio=None, seed=None):
        '''(training indices, validation indices) used for the vocabulary and for early stopping'''
        if self.data is None:
            self.load()
        return self.train_indices, self.validation_indices

    @staticmethod
    def subset(split, indices):
        '''Build a sub split (dict with X / y / rating / length) from a list of indices'''
        indices = np.asarray(indices, dtype=np.int64)
        result = {'X': [split['X'][int(index)] for index in indices],
                  'y': split['y'][indices]}
        for key in ('rating', 'length', 'full_length'):
            if key in split and split[key] is not None:
                result[key] = split[key][indices]
        return result

    def get_splits(self):
        '''Everything the method needs: train / validation / test splits and the vocabulary'''
        data = self.load()
        return {'train': self.subset(data['train'], self.train_indices),
                'validation': self.subset(data['train'], self.validation_indices),
                'test': data['test'],
                'vocabulary': self.vocabulary}

    def print_dataset_information(self):
        dataset.print_dataset_information(self)
        print('dataset statistics:')
        for key in sorted(self.statistics):
            print('  ' + str(key) + ': ' + str(self.statistics[key]))