'''
Crash-safe file helpers.
Atomic writes: data goes to a temp file, is flushed to disk, then renamed over
the target. A crash mid-write can never leave a half-written or corrupt file.
'''

import json
import os
import tempfile

import numpy as np
import torch


def _atomic(path, writer, mode):
    d = os.path.dirname(path) or '.'
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix='.tmp')
    try:
        with os.fdopen(fd, mode) as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)  # atomic on the same filesystem
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_text(path, text):
    _atomic(path, lambda f: f.write(text), 'w')


def atomic_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2))


def atomic_torch_save(obj, path):
    _atomic(path, lambda f: torch.save(obj, f), 'wb')


def atomic_np_save(path, arr):
    _atomic(path, lambda f: np.save(f, arr), 'wb')


def append_jsonl(path, record):
    """Append one JSON line and force it to disk (one line per epoch)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_json(path, default=None):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except (OSError, ValueError):
        return default