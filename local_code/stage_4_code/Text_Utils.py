'''
Text utilities shared by the Stage 4 text classification and text generation code.

Tokenizer (version 2), as documented in the report:

  * the text is lower-cased first, then the HTML line breaks of the IMDb pages are removed,
  * accents are folded to ASCII (NFKD, combining marks dropped) and curly apostrophes are
    turned into the plain apostrophe, so "don\u2019t" stays one token and "cafe" keeps its e,
  * a word is a run of [a-z0-9] that may contain inner apostrophes ("don't", "80's"),
  * the punctuation marks  ! ? . , ; : " ( ) -  are kept as separate tokens,
  * every other character (for example $ % & * / and non-Latin letters) is discarded.

Two optional switches support the cleaning ablation that the project description asks for
(removing stop words and punctuation).  The stop word list deliberately keeps the
negations ("not", "no", "never", ...), because removing them flips the meaning of a review.

TOKENIZER_VERSION is part of the cache keys of both data loaders, so changing the tokenizer
can never silently reuse an old cache.
'''

import re
import unicodedata

TOKENIZER_VERSION = 2

PAD_TOKEN = '<pad>'
UNK_TOKEN = '<unk>'
BOS_TOKEN = '<bos>'
EOS_TOKEN = '<eos>'

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
PAD_INDEX = 0
UNK_INDEX = 1
BOS_INDEX = 2
EOS_INDEX = 3

PUNCTUATION = frozenset('!?.,;:"()-')
_CLOSING_PUNCTUATION = frozenset('!?.,;:)')

_WORD_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[!?.,;:\"()\-]")
_BR_PATTERN = re.compile(r'<\s*br\s*/?\s*>')

# a standard English stop word list without any negation word
STOPWORDS = frozenset('''
a about above after again all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me
more most my myself of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom
why will with you your yours yourself yourselves s t d ll m o re ve y
'''.split())


def clean_text(text):
    '''Normalise one raw document: lower case, drop HTML line breaks, fold accents'''
    text = str(text).lower()
    text = _BR_PATTERN.sub(' ', text)
    text = text.replace('\u2019', "'").replace('\u2018', "'").replace('\u02bc', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(character for character in text if not unicodedata.combining(character))
    return text


def tokenize(text, remove_stopwords=False, remove_punctuation=False):
    '''Split one raw document into a list of tokens (see the module docstring)'''
    tokens = _WORD_PATTERN.findall(clean_text(text))
    if remove_punctuation:
        tokens = [token for token in tokens if token not in PUNCTUATION]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    return tokens


class Vocabulary:
    '''
    A token <-> index mapping built from a collection of tokenised documents.

    The four special tokens always occupy the indices 0..3, so `PAD_INDEX` can be handed to
    `nn.Embedding(padding_idx=...)` and the padding never contributes to the loss.  They
    count towards `max_size`, so `len(vocabulary)` never exceeds it.
    '''

    def __init__(self, min_freq=2, max_size=None, special_tokens=None):
        self.min_freq = int(min_freq)
        self.max_size = None if max_size is None else int(max_size)
        self.special_tokens = list(special_tokens if special_tokens else SPECIAL_TOKENS)
        self.token_to_index = {}
        self.index_to_token = []
        for token in self.special_tokens:
            self._add(token)

    # ------------------------------------------------------------------ building
    def _add(self, token):
        if token not in self.token_to_index:
            self.token_to_index[token] = len(self.index_to_token)
            self.index_to_token.append(token)

    def build(self, token_sequences):
        '''
        Add every token that occurs at least `min_freq` times, most frequent first (ties are
        broken alphabetically, so two runs always build the same vocabulary), until
        `max_size` entries including the special tokens are reached.
        '''
        counter = {}
        for tokens in token_sequences:
            for token in tokens:
                counter[token] = counter.get(token, 0) + 1

        candidates = [(token, count) for token, count in counter.items()
                      if count >= self.min_freq and token not in self.token_to_index]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        if self.max_size is not None:
            room = max(0, self.max_size - len(self.index_to_token))
            candidates = candidates[:room]
        for token, _ in candidates:
            self._add(token)
        self.n_types_seen = len(counter)
        return self

    # ------------------------------------------------------------------ encoding
    def encode(self, tokens, add_bos=False, add_eos=False):
        '''Convert a list of tokens into a list of indices, unknown tokens become <unk>'''
        indices = [self.token_to_index.get(token, UNK_INDEX) for token in tokens]
        if add_bos:
            indices = [BOS_INDEX] + indices
        if add_eos:
            indices = indices + [EOS_INDEX]
        return indices

    def count_unknown(self, tokens):
        '''Number of tokens that are not in the vocabulary'''
        return sum(1 for token in tokens if token not in self.token_to_index)

    def decode(self, indices, skip_special=True):
        '''Convert a list of indices back into a list of tokens'''
        tokens = []
        for index in indices:
            index = int(index)
            if index < 0 or index >= len(self.index_to_token):
                continue
            token = self.index_to_token[index]
            if skip_special and token in self.special_tokens:
                continue
            tokens.append(token)
        return tokens

    def decode_text(self, indices):
        '''Convert a list of indices into a readable string (special tokens are dropped)'''
        return detokenize(self.decode(indices))

    def __len__(self):
        return len(self.index_to_token)

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        return {'min_freq': self.min_freq,
                'max_size': self.max_size,
                'special_tokens': list(self.special_tokens),
                'index_to_token': list(self.index_to_token)}

    @classmethod
    def from_dict(cls, state):
        vocabulary = cls(min_freq=state['min_freq'], max_size=state['max_size'],
                         special_tokens=state['special_tokens'])
        for token in state['index_to_token']:
            vocabulary._add(token)
        return vocabulary


def detokenize(tokens):
    '''Join tokens into a string: no space before closing punctuation or after "("'''
    text = ''
    previous = ''
    for token in tokens:
        if not text:
            text = token
        elif token in _CLOSING_PUNCTUATION or previous == '(':
            text += token
        else:
            text += ' ' + token
        previous = token
    return text


def pad_sequences(sequences, pad_value=PAD_INDEX, max_length=None):
    '''Pad a list of index lists to the length of the longest one (right padding)'''
    import torch
    if max_length is not None:
        sequences = [sequence[:max_length] for sequence in sequences]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.int64)
    padded = torch.nn.utils.rnn.pad_sequence(
        [torch.as_tensor(sequence, dtype=torch.int64) for sequence in sequences],
        batch_first=True, padding_value=pad_value)
    return padded, lengths