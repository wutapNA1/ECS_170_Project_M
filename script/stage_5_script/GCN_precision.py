'''
Macro precision / recall / F1 (and accuracy) averaged over seeds.

Reads  <out_dir>/<dataset>/seed_<s>/metrics.json   (completed runs only)
Writes <out_dir>/aggregate/
    metrics_table.md           markdown table for README section 3.6
    metrics_table.tex          LaTeX table
    metrics_summary.json / .csv
    per_class_summary.csv      per-class precision, recall, F1 (mean over seeds)

Usage:
    python script_precision_table.py
    python script_precision_table.py --out_dir /full/path/to/result/stage_5_result
'''

import argparse
import csv
import glob
import os
import sys

import numpy as np

# path setup (assumes <project_root>/script/stage_5_script/ and <project_root>/local_code/stage_5_code/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
_STAGE5_CODE = os.path.join(_PROJECT_ROOT, 'local_code', 'stage_5_code')
for _p in (_PROJECT_ROOT, _STAGE5_CODE, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Safe_IO import atomic_json, atomic_write_text, read_json

TITLES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}


def class_names(data_root, name):
    """Class names in the same (sorted) order the loader uses for label ids."""
    path = os.path.join(data_root, name, 'node')
    if not os.path.isfile(path):
        return None
    labels = set()
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                labels.add(parts[-1])
    return sorted(labels)


def collect(out_dir, name):
    runs = []
    for d in sorted(glob.glob(os.path.join(out_dir, name, 'seed_*'))):
        status = (read_json(os.path.join(d, 'status.json'), {}) or {}).get('status')
        m = read_json(os.path.join(d, 'metrics.json'))
        if status != 'completed' or not m or 'per_class' not in m:
            print('  skipping {} (status: {})'.format(d, status))
            continue
        macro = m['per_class']['macro avg']
        runs.append({
            'accuracy': m['test_accuracy'],
            'precision': macro['precision'],
            'recall': macro['recall'],
            'f1': macro['f1-score'],
            'per_class': {k: v for k, v in m['per_class'].items() if k.isdigit()},
        })
    return runs


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def fmt(ms):
    return '${:.2f} \\pm {:.2f}$'.format(ms[0] * 100, ms[1] * 100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    p.add_argument('--out_dir', default=os.path.join('result', 'stage_5_result'))
    p.add_argument('--data_root', default=os.path.join('data', 'stage_5_data'))
    args = p.parse_args()
    for attr in ('out_dir', 'data_root'):
        if not os.path.isabs(getattr(args, attr)):
            setattr(args, attr, os.path.join(_PROJECT_ROOT, getattr(args, attr)))
    agg_dir = os.path.join(args.out_dir, 'aggregate')
    os.makedirs(agg_dir, exist_ok=True)

    summary, per_class_rows = {}, []
    for name in args.datasets:
        print('Collecting {}...'.format(name))
        runs = collect(args.out_dir, name)
        if not runs:
            print('  no completed runs with per-class metrics for {}'.format(name))
            continue
        summary[name] = {'n_runs': len(runs)}
        for key in ('accuracy', 'precision', 'recall', 'f1'):
            summary[name][key] = mean_std([r[key] for r in runs])

        names = class_names(args.data_root, name)
        for c in sorted(runs[0]['per_class'], key=int):
            row = {'dataset': name, 'class_id': int(c),
                   'class_name': names[int(c)] if names and int(c) < len(names) else c}
            for key, src in (('precision', 'precision'), ('recall', 'recall'), ('f1', 'f1-score')):
                row[key] = float(np.mean([r['per_class'][c][src] for r in runs]))
            per_class_rows.append(row)

    if not summary:
        print('Nothing to aggregate. Run the main experiment first.')
        return

    atomic_json(os.path.join(agg_dir, 'metrics_summary.json'), summary)

    with open(os.path.join(agg_dir, 'metrics_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'runs'] + [k + s for k in ('accuracy', 'precision', 'recall', 'f1')
                                          for s in ('_mean', '_std')])
        for name, s in summary.items():
            w.writerow([name, s['n_runs']] + [x for k in ('accuracy', 'precision', 'recall', 'f1') for x in s[k]])

    with open(os.path.join(agg_dir, 'per_class_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'class_id', 'class_name', 'precision', 'recall', 'f1'])
        for r in per_class_rows:
            w.writerow([r['dataset'], r['class_id'], r['class_name'], r['precision'], r['recall'], r['f1']])

    md = ['| Dataset | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |',
          '| :--- | :---: | :---: | :---: | :---: |']
    for name, s in summary.items():
        md.append('| {} | {} | {} | {} | {} |'.format(
            TITLES.get(name, name), fmt(s['accuracy']), fmt(s['precision']), fmt(s['recall']), fmt(s['f1'])))
    atomic_write_text(os.path.join(agg_dir, 'metrics_table.md'), '\n'.join(md) + '\n')

    tex = ['\\begin{table}[h]', '\\centering',
           '\\caption{Test performance (\\%), mean $\\pm$ standard deviation over random splits and initializations.}',
           '\\label{tab:gcn_metrics}', '\\begin{tabular}{lcccc}', '\\hline',
           'Dataset & Accuracy & Precision (macro) & Recall (macro) & F1 (macro) \\\\', '\\hline']
    for name, s in summary.items():
        tex.append('{} & {} & {} & {} & {} \\\\'.format(
            TITLES.get(name, name), fmt(s['accuracy']), fmt(s['precision']), fmt(s['recall']), fmt(s['f1'])))
    tex += ['\\hline', '\\end{tabular}', '\\end{table}', '']
    atomic_write_text(os.path.join(agg_dir, 'metrics_table.tex'), '\n'.join(tex))

    print('\nMacro metrics (%), mean +/- sample std:')
    for name, s in summary.items():
        print('  {:9s} acc {:.2f} +/- {:.2f} | precision {:.2f} +/- {:.2f} | recall {:.2f} +/- {:.2f} | F1 {:.2f} +/- {:.2f}'.format(
            TITLES.get(name, name),
            *[x * 100 for k in ('accuracy', 'precision', 'recall', 'f1') for x in s[k]]))
    print('\nPer-class (mean over seeds):')
    for r in per_class_rows:
        print('  {:9s} {:>16s}  P {:.3f}  R {:.3f}  F1 {:.3f}'.format(
            TITLES.get(r['dataset'], r['dataset']), str(r['class_name']), r['precision'], r['recall'], r['f1']))
    print('\nSaved to: {}'.format(agg_dir))


if __name__ == '__main__':
    main()