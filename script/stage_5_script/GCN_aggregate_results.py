'''
Aggregate multi-seed GCN results (mean and standard deviation).

Reads  <out_dir>/<dataset>/seed_<s>/{status,metrics,history}.json  (completed runs only)
Writes <out_dir>/aggregate/
    aggregate_summary.json
    aggregate_summary.csv
    results_table.tex                    (LaTeX table, ready to paste in the report)
    accuracy_bar_chart.png
    <dataset>_mean_learning_curves.png   (mean curves with a one-std band)

Usage:
    python script_aggregate_results.py
    python script_aggregate_results.py --out_dir /full/path/to/result/stage_5_result
'''

import argparse
import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# same path setup as script_run_gcn.py
# (assumes <project_root>/script/stage_5_script/ and <project_root>/local_code/stage_5_code/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
_STAGE5_CODE = os.path.join(_PROJECT_ROOT, 'local_code', 'stage_5_code')
for _p in (_PROJECT_ROOT, _STAGE5_CODE, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Safe_IO import atomic_json, atomic_write_text, read_json

DATASET_TITLES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}


def collect_runs(out_dir, name):
    runs = []
    for d in sorted(glob.glob(os.path.join(out_dir, name, 'seed_*'))):
        status = (read_json(os.path.join(d, 'status.json'), {}) or {}).get('status')
        metrics = read_json(os.path.join(d, 'metrics.json'))
        hist = read_json(os.path.join(d, 'history.json'))
        if status != 'completed' or not metrics or not hist:
            print('  skipping {} (status: {})'.format(d, status))
            continue
        runs.append({'seed': int(os.path.basename(d).split('_')[1]),
                     'metrics': metrics, 'hist': hist})
    return runs


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def plot_mean_curves(runs, name, path):
    n = min(len(r['hist']['train_loss']) for r in runs)
    ep = np.arange(1, n + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab in [('train', 'Train'), ('val', 'Validation'), ('test', 'Test')]:
        for panel, suffix in [(0, '_loss'), (1, '_acc')]:
            arr = np.array([r['hist'][key + suffix][:n] for r in runs])
            m = arr.mean(0)
            s = arr.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(m)
            ax[panel].plot(ep, m, label=lab)
            ax[panel].fill_between(ep, m - s, m + s, alpha=0.2)
    title = DATASET_TITLES.get(name, name)
    ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Cross-entropy loss')
    ax[0].set_title('{} loss (mean $\\pm$ std, {} seeds)'.format(title, len(runs)))
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy')
    ax[1].set_title('{} accuracy (mean $\\pm$ std, {} seeds)'.format(title, len(runs)))
    ax[0].legend(); ax[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def latex_table(rows):
    lines = ['\\begin{table}[h]',
             '\\centering',
             '\\caption{GCN node classification results on the test sets '
             '(mean $\\pm$ standard deviation over random splits and initializations).}',
             '\\label{tab:gcn_results}',
             '\\begin{tabular}{lcccc}',
             '\\hline',
             'Dataset & Runs & Train acc. (\\%) & Test acc. (\\%) & Macro F1 (\\%) \\\\',
             '\\hline']
    for r in rows:
        f1 = ('${:.2f} \\pm {:.2f}$'.format(r['f1_mean'] * 100, r['f1_std'] * 100)
              if r['f1_mean'] is not None else 'n/a')
        lines.append('{} & {} & ${:.2f} \\pm {:.2f}$ & ${:.2f} \\pm {:.2f}$ & {} \\\\'.format(
            r['title'], r['n_runs'],
            r['train_acc_mean'] * 100, r['train_acc_std'] * 100,
            r['acc_mean'] * 100, r['acc_std'] * 100, f1))
    lines += ['\\hline', '\\end{tabular}', '\\end{table}', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    p.add_argument('--out_dir', default=os.path.join('result', 'stage_5_result'))
    args = p.parse_args()
    if not os.path.isabs(args.out_dir):
        args.out_dir = os.path.join(_PROJECT_ROOT, args.out_dir)
    agg_dir = os.path.join(args.out_dir, 'aggregate')
    os.makedirs(agg_dir, exist_ok=True)

    rows, summary = [], {}
    for name in args.datasets:
        print('Collecting {}...'.format(name))
        runs = collect_runs(args.out_dir, name)
        if not runs:
            print('  no completed runs found for {}'.format(name))
            continue

        accs = [r['metrics']['test_accuracy'] for r in runs]
        f1s = [r['metrics']['macro_f1'] for r in runs if 'macro_f1' in r['metrics']]
        tr_accs = [r['hist']['train_acc'][-1] for r in runs]
        acc_m, acc_s = mean_std(accs)
        tr_m, tr_s = mean_std(tr_accs)
        f1_m, f1_s = mean_std(f1s) if f1s else (None, None)

        row = {'dataset': name, 'title': DATASET_TITLES.get(name, name), 'n_runs': len(runs),
               'seeds': [r['seed'] for r in runs],
               'acc_mean': acc_m, 'acc_std': acc_s,
               'f1_mean': f1_m, 'f1_std': f1_s,
               'train_acc_mean': tr_m, 'train_acc_std': tr_s,
               'per_seed_test_acc': accs}
        rows.append(row)
        summary[name] = row
        plot_mean_curves(runs, name, os.path.join(agg_dir, name + '_mean_learning_curves.png'))

    if not rows:
        print('Nothing to aggregate. Run script_run_gcn.py first.')
        return

    atomic_json(os.path.join(agg_dir, 'aggregate_summary.json'), summary)

    csv_path = os.path.join(agg_dir, 'aggregate_summary.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'runs', 'train_acc_mean', 'train_acc_std',
                    'test_acc_mean', 'test_acc_std', 'macro_f1_mean', 'macro_f1_std'])
        for r in rows:
            w.writerow([r['dataset'], r['n_runs'], r['train_acc_mean'], r['train_acc_std'],
                        r['acc_mean'], r['acc_std'], r['f1_mean'], r['f1_std']])

    atomic_write_text(os.path.join(agg_dir, 'results_table.tex'), latex_table(rows))

    # bar chart of test accuracy with std error bars
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar([r['title'] for r in rows], [r['acc_mean'] for r in rows],
           yerr=[r['acc_std'] for r in rows], capsize=6)
    ax.set_ylabel('Test accuracy'); ax.set_ylim(0, 1)
    ax.set_title('GCN test accuracy (mean $\\pm$ std)')
    plt.tight_layout()
    plt.savefig(os.path.join(agg_dir, 'accuracy_bar_chart.png'), dpi=200)
    plt.close(fig)

    print('\nTest accuracy (mean +/- std, sample std):')
    for r in rows:
        f1_txt = '' if r['f1_mean'] is None else ' | macro F1 {:.4f} +/- {:.4f}'.format(r['f1_mean'], r['f1_std'])
        print('  {:9s} {:.4f} +/- {:.4f} over {} run(s){}'.format(
            r['title'], r['acc_mean'], r['acc_std'], r['n_runs'], f1_txt))
    print('\nSaved to: {}'.format(agg_dir))


if __name__ == '__main__':
    main()