'''
Run GCN training on cora / citeseer / pubmed with crash-safe saving.

Examples:
    python script_run_gcn.py
    python script_run_gcn.py --datasets cora --seeds 42 43 44
    python script_run_gcn.py --resume          # continue after a crash

Output layout:
    results/
      summary.json                 (updated atomically after every run)
      faulthandler.log             (native crash traces)
      <dataset>/seed_<s>/
          status.json              running | completed | failed | interrupted
          log.jsonl                one line per epoch, fsynced
          checkpoint.pt            model + optimizer + history
          history.json
          metrics.json, embeddings.npy, test_predictions.npy, final_model.pt
          learning_curves.png
          error.txt                traceback if the run failed
'''

import argparse
import faulthandler
import os
import signal
import time
import traceback

import numpy as np
import torch

import sys

# Make `local_code` importable no matter where this script is launched from.
# Assumes this file lives in <project_root>/script/stage_5_script/ and the model
# files live in <project_root>/local_code/stage_5_code/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
_STAGE5_CODE = os.path.join(_PROJECT_ROOT, 'local_code', 'stage_5_code')
for _p in (_PROJECT_ROOT, _STAGE5_CODE, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Safe_IO import atomic_json, atomic_write_text, read_json
from GCN_Method import GCN
from GCN_Trainer import Trainer, plot_learning_curves
from Dataset_Loader_Node_Classification import Dataset_Loader


def _raise_interrupt(signum, frame):
    # turn SIGTERM / SIGHUP into KeyboardInterrupt so `finally` blocks run
    raise KeyboardInterrupt('received signal {}'.format(signum))


def install_signal_handlers():
    for name in ['SIGTERM', 'SIGHUP']:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_interrupt)


def run_one(name, seed, args):
    run_dir = os.path.join(args.out_dir, name, 'seed_{}'.format(seed))
    status_path = os.path.join(run_dir, 'status.json')
    metrics_path = os.path.join(run_dir, 'metrics.json')

    if args.resume and (read_json(status_path, {}) or {}).get('status') == 'completed':
        print('[{} seed {}] already completed, skipping'.format(name, seed))
        return 'completed', read_json(metrics_path, {})

    os.makedirs(run_dir, exist_ok=True)
    atomic_json(status_path, {'status': 'running', 'started': time.time()})
    trainer = None
    try:
        np.random.seed(seed)
        torch.manual_seed(seed)

        loader = Dataset_Loader(seed=seed, dName=name)
        loader.dataset_name = name
        loader.test_mode = args.test_mode
        loader.random_test_size = args.random_test_size
        loader.dataset_source_folder_path = os.path.join(args.data_root, name)
        data = loader.load()

        # save the exact split so results are reproducible
        atomic_json(os.path.join(run_dir, 'split.json'),
                    {k: v.tolist() for k, v in data['train_test_val'].items()})

        n_in = data['graph']['X'].shape[1]
        n_cls = int(data['graph']['y'].max()) + 1
        model = GCN(n_in, args.hidden, n_cls, args.dropout)
        trainer = Trainer(model, data, run_dir, lr=args.lr, weight_decay=args.wd,
                          epochs=args.epochs, ckpt_every=args.ckpt_every,
                          wd_mode=args.wd_mode, early_stop=args.early_stop, patience=args.patience,
                          run_info={'protocol': args.protocol, 'test_mode': args.test_mode,
                                    'wd_mode': args.wd_mode, 'early_stop_enabled': args.early_stop})
        trainer.fit(resume=args.resume)
        metrics = trainer.evaluate_and_save()
        plot_learning_curves(trainer.hist, os.path.join(run_dir, 'learning_curves.png'),
                             '{} (seed {})'.format(name, seed))
        atomic_json(status_path, {'status': 'completed', 'finished': time.time()})
        return 'completed', metrics

    except BaseException as e:  # includes KeyboardInterrupt from signals
        status = 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'
        try:
            atomic_write_text(os.path.join(run_dir, 'error.txt'), traceback.format_exc())
            atomic_json(status_path, {'status': status, 'error': repr(e), 'time': time.time()})
            hist = read_json(os.path.join(run_dir, 'history.json'))
            if hist and hist['train_loss']:  # plot whatever was trained before the crash
                plot_learning_curves(hist, os.path.join(run_dir, 'learning_curves_partial.png'),
                                     '{} (seed {}, partial)'.format(name, seed))
        except Exception:
            pass
        print('[{} seed {}] {}: {!r}'.format(name, seed, status, e))
        if status == 'interrupted':
            raise  # stop the whole sweep, but everything is already saved
        return status, {}


def update_summary(path, key, status, metrics):
    summary = read_json(path, {}) or {}
    summary[key] = {'status': status, 'test_accuracy': metrics.get('test_accuracy'),
                    'macro_f1': metrics.get('macro_f1')}
    atomic_json(path, summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    p.add_argument('--data_root', default='data/stage_5_data')
    # default: result/stage_5_result (assignment protocol); other protocols get their own subfolder
    p.add_argument('--out_dir', default=None)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--ckpt_every', type=int, default=10)
    # protocol: 'assignment' = class-balanced test set, weight decay on all parameters, 200 epochs
    #           'published'  = 1000 random test nodes, weight decay on first layer, early stopping
    p.add_argument('--protocol', choices=['assignment', 'published'], default='assignment')
    p.add_argument('--test_mode', choices=['balanced', 'random'], default=None)
    p.add_argument('--wd_mode', choices=['all', 'first'], default=None)
    p.add_argument('--early_stop', choices=['yes', 'no'], default=None)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--random_test_size', type=int, default=1000)
    p.add_argument('--resume', action='store_true',
                   help='skip completed runs and continue partial ones from checkpoint')
    args = p.parse_args()

    # fill in protocol defaults; explicit flags override them
    protocols = {'assignment': {'test_mode': 'balanced', 'wd_mode': 'all', 'early_stop': 'no'},
                 'published':  {'test_mode': 'random',   'wd_mode': 'first', 'early_stop': 'yes'}}
    for k, val in protocols[args.protocol].items():
        if getattr(args, k) is None:
            setattr(args, k, val)
    combo = {'test_mode': args.test_mode, 'wd_mode': args.wd_mode, 'early_stop': args.early_stop}
    args.early_stop = (args.early_stop == 'yes')
    if args.out_dir is None:  # never mix different protocols in one results folder
        base = os.path.join('result', 'stage_5_result')
        if combo == protocols['assignment']:
            args.out_dir = base
        elif combo == protocols['published']:
            args.out_dir = os.path.join(base, 'published_protocol')
        else:
            args.out_dir = os.path.join(base, 'custom_{}_{}_es{}'.format(
                combo['test_mode'], combo['wd_mode'], combo['early_stop']))
    print('Protocol: test={}, weight decay={}, early stopping={} | results in {}'.format(
        args.test_mode, args.wd_mode, args.early_stop, args.out_dir))

    # resolve relative paths against the project root, not the launch folder
    if not os.path.isabs(args.data_root):
        args.data_root = os.path.join(_PROJECT_ROOT, args.data_root)
    if not os.path.isabs(args.out_dir):
        args.out_dir = os.path.join(_PROJECT_ROOT, args.out_dir)

    # fail fast with a helpful message instead of failing every dataset
    missing = [n for n in args.datasets
               if not (os.path.isfile(os.path.join(args.data_root, n, 'node'))
                       and os.path.isfile(os.path.join(args.data_root, n, 'link')))]
    if missing:
        print('Could not find "node" and "link" files for: {}'.format(missing))
        print('Looked in: {}'.format(args.data_root))
        if os.path.isdir(args.data_root):
            print('Contents: {}'.format(sorted(os.listdir(args.data_root))))
        else:
            print('That folder does not exist.')
        print('Fix: pass --data_root /full/path/to/folder (it must contain '
              '<dataset>/node and <dataset>/link).')
        return

    os.makedirs(args.out_dir, exist_ok=True)
    install_signal_handlers()
    fh = open(os.path.join(args.out_dir, 'faulthandler.log'), 'a')
    faulthandler.enable(file=fh)  # writes a trace on segfaults / fatal errors

    summary_path = os.path.join(args.out_dir, 'summary.json')
    try:
        for name in args.datasets:
            for seed in args.seeds:
                print('\n===== {} | seed {} ====='.format(name, seed))
                status, metrics = run_one(name, seed, args)
                update_summary(summary_path, '{}/seed_{}'.format(name, seed), status, metrics)
    except KeyboardInterrupt:
        print('\nInterrupted. Progress saved; rerun with --resume to continue.')
    finally:
        fh.close()

    # aggregate over seeds for the report
    summary = read_json(summary_path, {}) or {}
    print('\nSummary:')
    for name in args.datasets:
        accs = [v['test_accuracy'] for k, v in summary.items()
                if k.startswith(name + '/') and v.get('test_accuracy') is not None]
        if accs:
            print('  {:9s} acc = {:.4f} +/- {:.4f} over {} run(s)'.format(
                name, np.mean(accs), np.std(accs), len(accs)))


if __name__ == '__main__':
    main()