'''
Concrete ResultModule class that loads a Stage 4 result file back into memory.

Changes with respect to the first version:

  * Safe unpickling by default: only plain Python containers and NumPy arrays can be
    loaded, so a result file received from someone else cannot execute code.  Pass
    `safe=False` only for files you wrote yourself that contain other classes.
  * A missing file name is an error (it used to become the file "None").
  * `expected_config` compares the stored `config` with the settings you expect and raises
    when they differ, so a stale file from an earlier run cannot feed old numbers into a new
    table.
  * If the file is corrupt, the `.bak` copy that the atomic writer keeps is tried.
'''

import os
import pickle

from local_code.base_class.result import result

_SAFE_BUILTINS = {'dict', 'list', 'tuple', 'set', 'frozenset', 'int', 'float', 'str', 'bool',
                  'complex', 'bytes', 'bytearray', 'slice', 'range'}
_SAFE_GLOBALS = {
    ('collections', 'OrderedDict'),
    ('numpy', 'dtype'), ('numpy', 'ndarray'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer'),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'builtins' and name in _SAFE_BUILTINS:
            return super().find_class(module, name)
        if (module, name) in _SAFE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError('blocked: ' + module + '.' + name
                                     + ' (load with safe=False only if you trust the file)')


class Result_Loader(result):
    data = None
    fold_count = None
    result_destination_folder_path = None
    result_destination_file_name = None
    safe = True
    expected_config = None          # e.g. {'rnn_type': 'gru', 'pooling': 'last', 'seed': 1}

    def _destination_path(self):
        if not self.result_destination_file_name:
            raise ValueError('result_destination_file_name is not set')
        folder = self.result_destination_folder_path or '.'
        file_name = str(self.result_destination_file_name)
        if self.fold_count is not None:
            file_name += '_' + str(self.fold_count)
        return os.path.join(folder, file_name)

    def _read(self, path):
        with open(path, 'rb') as file:
            return _SafeUnpickler(file).load() if self.safe else pickle.load(file)

    def load(self):
        print('loading results...')
        path = self._destination_path()
        loaded = None
        for candidate in (path, path + '.bak'):
            if not os.path.exists(candidate):
                continue
            try:
                loaded = self._read(candidate)
                print('  result loaded from ' + candidate)
                break
            except Exception as error:
                print('  could not read ' + candidate + ': ' + repr(error))
        if loaded is None:
            raise FileNotFoundError('result file not found or unreadable: ' + path)
        self.data = loaded
        self.verify()
        return self.data

    def verify(self):
        '''Raise when the stored config differs from `expected_config`'''
        if not self.expected_config:
            return
        stored = (self.data or {}).get('config') if isinstance(self.data, dict) else None
        if not isinstance(stored, dict):
            raise ValueError('the result file has no config to compare with')
        wrong = {key: (stored.get(key), value) for key, value in self.expected_config.items()
                 if stored.get(key) != value}
        if wrong:
            raise ValueError('stale or wrong result file, (stored, expected): ' + str(wrong))