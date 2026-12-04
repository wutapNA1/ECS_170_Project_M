'''
Crash-safe persistence for the Stage 4 experiments.

Nothing in this module knows about the models.  It provides

  * `atomic_write*`      : write to a temporary file, fsync, then rename over the target, so a
                           power cut or a killed process can never leave a half written file;
                           the previous version is kept as `<file>.bak`,
  * `TrainingCheckpointer`: one checkpoint file per training run, written after EVERY epoch
                           (model, optimizer, history, best weights, patience counter, random
                           number generator states) and used to resume the run exactly where
                           it stopped,
  * `STOP`               : a flag set by Ctrl+C / SIGTERM / console close; training finishes the
                           current epoch, saves the checkpoint and raises TrainingInterrupted
                           (a second Ctrl+C stops immediately; the last epoch checkpoint is safe),
  * `update_status`      : a small JSON manifest of which experiment is pending / running / done,
  * `start_logging`      : copies everything printed to a log file (flushed line by line).

What can be lost when the computer switches off in the middle of training: the epoch that was
running at that moment, never anything older.
'''

import json
import os
import pickle
import random
import signal
import sys
import time


class TrainingInterrupted(Exception):
    '''Raised after the checkpoint of the current epoch has been written'''


# ----------------------------------------------------------------------------------------
# atomic file writes
# ----------------------------------------------------------------------------------------
def _fsync_directory(folder):
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except Exception:
        return                      # Windows cannot open a directory; the rename is enough
    try:
        os.fsync(descriptor)
    except Exception:
        pass
    finally:
        os.close(descriptor)


def atomic_write(path, writer, mode='wb', keep_backup=False):
    '''writer(file) fills a temporary file that then replaces `path` in one atomic step'''
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    temporary = path + '.tmp'
    kwargs = {} if 'b' in mode else {'encoding': 'utf-8', 'newline': ''}
    with open(temporary, mode, **kwargs) as file:
        writer(file)
        file.flush()
        os.fsync(file.fileno())
    if keep_backup and os.path.exists(path):
        os.replace(path, path + '.bak')
    os.replace(temporary, path)
    _fsync_directory(folder)
    return path


def atomic_write_json(path, obj, keep_backup=False):
    return atomic_write(path, lambda file: json.dump(obj, file, indent=2, default=_json_default),
                        mode='w', keep_backup=keep_backup)


def atomic_write_pickle(path, obj, keep_backup=True):
    return atomic_write(path, lambda file: pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL),
                        mode='wb', keep_backup=keep_backup)


def atomic_write_text(path, text):
    return atomic_write(path, lambda file: file.write(text), mode='w')


def _json_default(value):
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass
    return str(value)


def load_with_backup(path, loader):
    '''loader(file) for `path`; when the file is missing or corrupt, try `path.bak`'''
    for candidate in (path, path + '.bak'):
        if not os.path.exists(candidate):
            continue
        try:
            with open(candidate, 'rb') as file:
                return loader(file)
        except Exception as error:
            print('  warning: could not read ' + candidate + ' (' + repr(error) + ')')
    return None


# ----------------------------------------------------------------------------------------
# stop flag
# ----------------------------------------------------------------------------------------
class StopFlag:
    '''Set by SIGINT / SIGTERM / SIGBREAK / SIGHUP; polled once per epoch by the trainers'''

    def __init__(self):
        self.requested = False
        self.reason = ''

    def install(self):
        for name in ('SIGINT', 'SIGTERM', 'SIGBREAK', 'SIGHUP'):
            number = getattr(signal, name, None)
            if number is None:
                continue
            try:
                signal.signal(number, self._handle)
            except (ValueError, OSError):
                pass                # not the main thread, or the signal is not supported here
        return self

    def _handle(self, number, frame):
        if self.requested:
            raise KeyboardInterrupt('second stop request, stopping immediately')
        self.requested = True
        self.reason = 'signal ' + str(number)
        print('\n  stop requested (' + self.reason + '): finishing the current epoch, saving '
              'the checkpoint, then exiting.  Press Ctrl+C again to stop at once '
              '(the last finished epoch is already saved).', flush=True)

    def check(self):
        if self.requested:
            raise TrainingInterrupted(self.reason)


STOP = StopFlag()


# ----------------------------------------------------------------------------------------
# random number generator states
# ----------------------------------------------------------------------------------------
def capture_rng_state():
    import numpy as np
    import torch
    return {'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])
        except Exception:
            pass


# ----------------------------------------------------------------------------------------
# per run checkpoint
# ----------------------------------------------------------------------------------------
class TrainingCheckpointer:
    '''
    One checkpoint file per training run.

    `signature` describes the run (settings and data sizes).  A checkpoint written by a
    different configuration is ignored, so a changed setting can never resume stale weights.
    '''

    def __init__(self, path, signature):
        self.path = path
        self.signature = json.loads(json.dumps(signature, default=_json_default))

    def save(self, payload):
        import torch
        payload = dict(payload)
        payload['signature'] = self.signature
        payload['saved_at'] = time.time()
        atomic_write(self.path, lambda file: torch.save(payload, file), keep_backup=True)

    def load(self):
        import torch

        def loader(file):
            return torch.load(file, map_location='cpu', weights_only=False)

        state = load_with_backup(self.path, loader)
        if state is None:
            return None
        if state.get('signature') != self.signature:
            print('  checkpoint ' + self.path + ' belongs to a different configuration, ignored')
            return None
        return state

    def remove(self):
        for candidate in (self.path, self.path + '.bak', self.path + '.tmp'):
            if os.path.exists(candidate):
                os.remove(candidate)


# ----------------------------------------------------------------------------------------
# status manifest and logging
# ----------------------------------------------------------------------------------------
def read_status(path):
    if not os.path.exists(path):
        return {}
    loaded = load_with_backup(path, lambda file: json.loads(file.read().decode('utf-8')))
    return loaded if isinstance(loaded, dict) else {}


def update_status(path, key, **fields):
    status = read_status(path)
    entry = status.get(key, {})
    entry.update(fields)
    entry['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    status[key] = entry
    atomic_write_json(path, status, keep_backup=True)
    return status


class _Tee:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        try:
            self.stream.write(text)
        except Exception:
            pass
        try:
            self.log_file.write(text)
            self.log_file.flush()
        except Exception:
            pass
        return len(text)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass
        try:
            self.log_file.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_logging(path):
    '''Copy stdout and stderr to `path` (appended, flushed on every write)'''
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    log_file = open(path, 'a', encoding='utf-8')
    log_file.write('\n===== ' + time.strftime('%Y-%m-%d %H:%M:%S') + ' =====\n')
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file