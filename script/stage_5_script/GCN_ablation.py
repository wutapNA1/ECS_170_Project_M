'''
Ablation study for the GCN (hidden dimension, depth, dropout) with crash-safe saving.

Every configuration is run on all datasets and seeds. For a given seed, the same
train/test split is used by every configuration, so the comparison is controlled.

Examples:
    python script_run_ablation.py
    python script_run_ablation.py --datasets cora --configs default hidden_64
    python script_run_ablation.py --resume            # continue after a crash
    python script_run_ablation.py --aggregate_only    # rebuild tables and plots only

Output layout (under result/stage_5_result/ablation/):
    <config>/<dataset>/seed_<s>/   same files as the main runs (status, log, checkpoint, metrics...)
    ablation_summary.json          per-run status (updated atomically after every run)
    ablation_aggregate.json / .csv
    ablation_table.md              markdown table to paste into the README
    ablation_table.tex             LaTeX table
    ablation_plot.png              accuracy against hidden size, depth and dropout
'''

import argparse
import csv
import faulthandler
import os
import signal
import sys
import time
import traceback

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# path setup (assumes <project_root>/script/stage_5_script/ and <project_root>/local_code/stage_5_code/)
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

# ---------------------------------------------------------------------------
# Configurations: one factor changed at a time from the default
# ---------------------------------------------------------------------------
CONFIGS = {
    'default':     {'hidden': 16, 'layers': 2, 'dropout': 0.5},
    'hidden_8':    {'hidden': 8,  'layers': 2, 'dropout': 0.5},
    'hidden_32':   {'hidden': 32, 'layers': 2, 'dropout': 0.5},
    'hidden_64':   {'hidden': 64, 'layers': 2, 'dropout': 0.5},
    'layers_1':    {'hidden': 16, 'layers': 1, 'dropout': 0.5},
    'layers_3':    {'hidden': 16, 'layers': 3, 'dropout': 0.5},
    'dropout_0':   {'hidden': 16, 'layers': 2, 'dropout': 0.0},
    'dropout_0p8': {'hidden': 16, 'layers': 2, 'dropout': 0.8},
}

LABELS = {
    'default': 'Default (2 layers, hidden 16, dropout 0.5)',
    'hidden_8': 'Hidden 8', 'hidden_32': 'Hidden 32', 'hidden_64': 'Hidden 64',
    'layers_1': '1 layer', 'layers_3': '3 layers',
    'dropout_0': 'Dropout 0.0', 'dropout_0p8': 'Dropout 0.8',
}

# for the plot: x-axis tick label and config name, per factor
FACTORS = {
    'Hidden dimension': [('8', 'hidden_8'), ('16', 'default'), ('32', 'hidden_32'), ('64', 'hidden_64')],
    'Depth (layers)':   [('1', 'layers_1'), ('2', 'default'), ('3', 'layers_3')],
    'Dropout':          [('0.0', 'dropout_0'), ('0.5', 'default'), ('0.8', 'dropout_0p8')],
}

DATASET_TITLES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}


# ---------------------------------------------------------------------------
# Crash handling
# ---------------------------------------------------------------------------
def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt('received signal {}'.format(signum))


def install_signal_handlers():
    for name in ['SIGTERM', 'SIGHUP']:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_interrupt)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run_one(cfg_name, cfg, name, seed, args):
    run_dir = os.path.join(args.out_dir, cfg_name, name, 'seed_{}'.format(seed))
    status_path = os.path.join(run_dir, 'status.json')

    if args.resume and (read_json(status_path, {}) or {}).get('status') == 'completed':
        print('[{} | {} | seed {}] already completed, skipping'.format(cfg_name, name, seed))
        return 'completed'

    os.makedirs(run_dir, exist_ok=True)
    atomic_json(status_path, {'status': 'running', 'started': time.time(), 'config': cfg})
    try:
        np.random.seed(seed)
        torch.manual_seed(seed)

        loader = Dataset_Loader(seed=seed, dName=name)
        loader.dataset_name = name
        loader.dataset_source_folder_path = os.path.join(args.data_root, name)
        data = loader.load()

        n_in = data['graph']['X'].shape[1]
        n_cls = int(data['graph']['y'].max()) + 1
        model = GCN(n_in, cfg['hidden'], n_cls, cfg['dropout'], n_layers=cfg['layers'])
        trainer = Trainer(model, data, run_dir, lr=args.lr, weight_decay=args.wd,
                          epochs=args.epochs, ckpt_every=args.ckpt_every, verbose=False)
        trainer.fit(resume=True)
        metrics = trainer.evaluate_and_save()
        metrics['config'] = cfg
        atomic_json(os.path.join(run_dir, 'metrics.json'), metrics)
        atomic_json(status_path, {'status': 'completed', 'finished': time.time(), 'config': cfg})
        return 'completed'

    except BaseException as e:
        status = 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'
        try:
            atomic_write_text(os.path.join(run_dir, 'error.txt'), traceback.format_exc())
            atomic_json(status_path, {'status': status, 'error': repr(e), 'time': time.time()})
        except Exception:
            pass
        print('[{} | {} | seed {}] {}: {!r}'.format(cfg_name, name, seed, status, e))
        if status == 'interrupted':
            raise  # stop the sweep; everything so far is saved
        return status


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def collect(out_dir, cfg_names, datasets):
    table = {}
    for cfg in cfg_names:
        table[cfg] = {}
        for ds in datasets:
            accs, f1s = [], []
            seed_dirs = []
            base = os.path.join(out_dir, cfg, ds)
            if os.path.isdir(base):
                seed_dirs = sorted(d for d in os.listdir(base) if d.startswith('seed_'))
            for sd in seed_dirs:
                run_dir = os.path.join(base, sd)
                status = (read_json(os.path.join(run_dir, 'status.json'), {}) or {}).get('status')
                m = read_json(os.path.join(run_dir, 'metrics.json'))
                if status != 'completed' or not m:
                    continue
                accs.append(m['test_accuracy'])
                if 'macro_f1' in m:
                    f1s.append(m['macro_f1'])
            if accs:
                am, asd = mean_std(accs)
                fm, fsd = mean_std(f1s) if f1s else (None, None)
                table[cfg][ds] = {'n_runs': len(accs), 'acc_mean': am, 'acc_std': asd,
                                  'f1_mean': fm, 'f1_std': fsd, 'per_seed_acc': accs}
    return table


def cell(entry):
    if entry is None:
        return 'n/a'
    return '${:.2f} \\pm {:.2f}$'.format(entry['acc_mean'] * 100, entry['acc_std'] * 100)


def write_outputs(out_dir, table, cfg_names, datasets):
    atomic_json(os.path.join(out_dir, 'ablation_aggregate.json'), table)

    with open(os.path.join(out_dir, 'ablation_aggregate.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'dataset', 'runs', 'test_acc_mean', 'test_acc_std',
                    'macro_f1_mean', 'macro_f1_std'])
        for cfg in cfg_names:
            for ds in datasets:
                e = table[cfg].get(ds)
                if e:
                    w.writerow([cfg, ds, e['n_runs'], e['acc_mean'], e['acc_std'],
                                e['f1_mean'], e['f1_std']])

    # markdown table (matches the README format)
    head = '| Configuration | ' + ' | '.join(DATASET_TITLES[d] + ' acc. (%)' for d in datasets) + ' |'
    sep = '| :--- | ' + ' | '.join(':---:' for _ in datasets) + ' |'
    rows = [head, sep]
    for cfg in cfg_names:
        rows.append('| {} | {} |'.format(LABELS[cfg], ' | '.join(cell(table[cfg].get(d)) for d in datasets)))
    atomic_write_text(os.path.join(out_dir, 'ablation_table.md'), '\n'.join(rows) + '\n')

    # LaTeX table
    tex = ['\\begin{table}[h]', '\\centering',
           '\\caption{Ablation study: test accuracy (\\%), mean $\\pm$ standard deviation over random splits and initializations.}',
           '\\label{tab:gcn_ablation}',
           '\\begin{tabular}{l' + 'c' * len(datasets) + '}', '\\hline',
           'Configuration & ' + ' & '.join(DATASET_TITLES[d] for d in datasets) + ' \\\\', '\\hline']
    for cfg in cfg_names:
        tex.append('{} & {} \\\\'.format(LABELS[cfg], ' & '.join(cell(table[cfg].get(d)) for d in datasets)))
    tex += ['\\hline', '\\end{tabular}', '\\end{table}', '']
    atomic_write_text(os.path.join(out_dir, 'ablation_table.tex'), '\n'.join(tex))

    # plot: accuracy against each factor, one line per dataset
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, (factor, points) in zip(axes, FACTORS.items()):
        for ds in datasets:
            xs, ms, ss = [], [], []
            for label, cfg in points:
                e = table.get(cfg, {}).get(ds)
                if e:
                    xs.append(label); ms.append(e['acc_mean']); ss.append(e['acc_std'])
            if xs:
                ax.errorbar(xs, ms, yerr=ss, marker='o', capsize=4, label=DATASET_TITLES[ds])
        ax.set_xlabel(factor); ax.set_ylabel('Test accuracy')
        ax.set_title(factor)
        ax.legend()
    fig.suptitle('GCN ablation (mean $\\pm$ std over seeds)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ablation_plot.png'), dpi=200)
    plt.close(fig)

    print('\nTest accuracy (%), mean +/- sample std:')
    print('  {:44s}'.format('Configuration') + ''.join('{:>18s}'.format(DATASET_TITLES[d]) for d in datasets))
    for cfg in cfg_names:
        line = '  {:44s}'.format(LABELS[cfg])
        for d in datasets:
            e = table[cfg].get(d)
            line += '{:>18s}'.format('n/a' if e is None else '{:.2f} +/- {:.2f}'.format(e['acc_mean'] * 100, e['acc_std'] * 100))
        print(line)
    print('\nSaved to: {}'.format(out_dir))


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    p.add_argument('--configs', nargs='+', default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    p.add_argument('--data_root', default=os.path.join('data', 'stage_5_data'))
    p.add_argument('--out_dir', default=os.path.join('result', 'stage_5_result', 'ablation'))
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--ckpt_every', type=int, default=10)
    p.add_argument('--resume', action='store_true',
                   help='skip completed runs and continue partial ones from checkpoint')
    p.add_argument('--aggregate_only', action='store_true',
                   help='do not train; just rebuild tables and plots from saved results')
    args = p.parse_args()

    if not os.path.isabs(args.data_root):
        args.data_root = os.path.join(_PROJECT_ROOT, args.data_root)
    if not os.path.isabs(args.out_dir):
        args.out_dir = os.path.join(_PROJECT_ROOT, args.out_dir)

    if not args.aggregate_only:
        missing = [n for n in args.datasets
                   if not (os.path.isfile(os.path.join(args.data_root, n, 'node'))
                           and os.path.isfile(os.path.join(args.data_root, n, 'link')))]
        if missing:
            print('Could not find "node" and "link" files for: {}'.format(missing))
            print('Looked in: {}. Pass --data_root /full/path/to/folder.'.format(args.data_root))
            return

        os.makedirs(args.out_dir, exist_ok=True)
        install_signal_handlers()
        fh = open(os.path.join(args.out_dir, 'faulthandler.log'), 'a')
        faulthandler.enable(file=fh)
        summary_path = os.path.join(args.out_dir, 'ablation_summary.json')
        total = len(args.configs) * len(args.datasets) * len(args.seeds)
        done = 0
        try:
            for cfg_name in args.configs:
                for name in args.datasets:
                    for seed in args.seeds:
                        done += 1
                        print('\n===== [{}/{}] {} | {} | seed {} ====='.format(done, total, cfg_name, name, seed))
                        status = run_one(cfg_name, CONFIGS[cfg_name], name, seed, args)
                        s = read_json(summary_path, {}) or {}
                        s['{}/{}/seed_{}'.format(cfg_name, name, seed)] = status
                        atomic_json(summary_path, s)
                        m = read_json(os.path.join(args.out_dir, cfg_name, name, 'seed_{}'.format(seed), 'metrics.json'))
                        if status == 'completed' and m:
                            print('  test accuracy: {:.4f}'.format(m['test_accuracy']))
        except KeyboardInterrupt:
            print('\nInterrupted. Progress saved; rerun with --resume to continue.')
        finally:
            fh.close()

    os.makedirs(args.out_dir, exist_ok=True)
    table = collect(args.out_dir, args.configs, args.datasets)
    write_outputs(args.out_dir, table, args.configs, args.datasets)


if __name__ == '__main__':
    main()