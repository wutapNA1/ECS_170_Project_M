'''
Diagnose why our Citeseer accuracy is below the published GCN result.

PART 1 (no training, fast) uses the saved results of the main experiment:
  A. Dataset statistics for cora / citeseer / pubmed: node and link counts, links with
     unknown node ids, self loops, isolated nodes, edge homophily, nodes with all-zero
     features, class distribution.
  B. Test accuracy by node degree (isolated nodes vs connected nodes).
  C. Per-class recall and the main class confusions.
  D. Accuracy re-weighted to the natural class distribution. Our test sets are
     class-balanced, the published protocol uses randomly drawn test nodes.

PART 2 (--run_variants, retrains) changes the training protocol one piece at a time:
  baseline                   our current setup (weight decay on all parameters, 200 epochs, balanced test)
  wd_first_layer_only        weight decay only on the first layer weight matrix (as in the original GCN)
  early_stopping             stop when validation loss exceeds the mean of the previous 10 epochs
  wd_first_plus_early_stop   both of the above
  baseline_random_test       baseline, but tested on 1000 random nodes instead of a class-balanced set
  kipf_protocol              weight decay on first layer + early stopping + 1000 random test nodes

Usage:
    python script_citeseer_diagnosis.py                       # part 1 only
    python script_citeseer_diagnosis.py --run_variants        # parts 1 and 2 on Citeseer
    python script_citeseer_diagnosis.py --run_variants --variant_datasets citeseer cora pubmed
    python script_citeseer_diagnosis.py --run_variants --variants_only

Part 2 saves after every run to <out_dir>/diagnosis/variants_<dataset>.json and skips finished
runs when started again, so it can be restarted after a crash.
'''

import argparse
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

VARIANTS = {
    'baseline':                 {'wd_mode': 'all',   'early_stop': False, 'test': 'balanced'},
    'wd_first_layer_only':      {'wd_mode': 'first', 'early_stop': False, 'test': 'balanced'},
    'early_stopping':           {'wd_mode': 'all',   'early_stop': True,  'test': 'balanced'},
    'wd_first_plus_early_stop': {'wd_mode': 'first', 'early_stop': True,  'test': 'balanced'},
    'baseline_random_test':     {'wd_mode': 'all',   'early_stop': False, 'test': 'random'},
    'kipf_protocol':            {'wd_mode': 'first', 'early_stop': True,  'test': 'random'},
}


# ---------------------------------------------------------------------------
# Part 1: analysis from files
# ---------------------------------------------------------------------------
def parse_dataset(data_root, name):
    """Parse the raw node and link files the same way the loader does."""
    ids, labels, zero_feat, n_feat = [], [], 0, 0
    with open(os.path.join(data_root, name, 'node')) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            ids.append(parts[0])
            labels.append(parts[-1])
            feats = np.asarray(parts[1:-1], dtype=np.float32)
            n_feat = len(feats)
            if feats.sum() == 0:
                zero_feat += 1

    id2idx = {i: k for k, i in enumerate(ids)}
    classes = sorted(set(labels))
    cls2idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2idx[l] for l in labels], dtype=np.int64)
    n = len(ids)

    pairs, unknown, link_lines = [], 0, 0
    with open(os.path.join(data_root, name, 'link')) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            link_lines += 1
            a, b = parts[0], parts[1]
            if a in id2idx and b in id2idx:
                pairs.append((id2idx[a], id2idx[b]))
            else:
                unknown += 1
    E = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    self_loops = int((E[:, 0] == E[:, 1]).sum())
    E = E[E[:, 0] != E[:, 1]]
    keys = np.unique(np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1]))
    lo, hi = keys // n, keys % n
    deg = np.bincount(lo, minlength=n) + np.bincount(hi, minlength=n)
    counts = np.bincount(y, minlength=len(classes))

    return {
        'name': name, 'n': n, 'n_features': n_feat, 'classes': classes, 'y': y, 'deg': deg,
        'freq': counts / counts.sum(), 'class_counts': counts.tolist(),
        'link_lines': link_lines, 'unknown_links': unknown, 'self_loops': self_loops,
        'undirected_edges': int(len(keys)),
        'isolated': int((deg == 0).sum()),
        'mean_degree': float(deg.mean()),
        'edge_homophily': float((y[lo] == y[hi]).mean()),
        'zero_feature_nodes': zero_feat,
    }


def dataset_stats_lines(infos):
    lines = ['## A. Dataset statistics', '',
             '| Statistic | ' + ' | '.join(TITLES[i['name']] for i in infos) + ' |',
             '| :--- | ' + ' | '.join(':---:' for _ in infos) + ' |']
    rows = [('Nodes', lambda i: i['n']), ('Features', lambda i: i['n_features']),
            ('Classes', lambda i: len(i['classes'])),
            ('Link lines in file', lambda i: i['link_lines']),
            ('Links with unknown node id', lambda i: i['unknown_links']),
            ('Self loops', lambda i: i['self_loops']),
            ('Unique undirected edges', lambda i: i['undirected_edges']),
            ('Mean degree', lambda i: '{:.2f}'.format(i['mean_degree'])),
            ('Isolated nodes (degree 0)', lambda i: '{} ({:.1f}%)'.format(i['isolated'], 100 * i['isolated'] / i['n'])),
            ('Edge homophily (same-label edges)', lambda i: '{:.3f}'.format(i['edge_homophily'])),
            ('Nodes with all-zero features', lambda i: i['zero_feature_nodes'])]
    for label, fn in rows:
        lines.append('| {} | {} |'.format(label, ' | '.join(str(fn(i)) for i in infos)))
    lines += ['', 'Class distribution (fraction of nodes):', '']
    for i in infos:
        lines.append('- {}: '.format(TITLES[i['name']]) +
                     ', '.join('{} {:.1f}%'.format(c, 100 * f) for c, f in zip(i['classes'], i['freq'])))
    lines.append('')
    return lines


def load_runs(out_dir, info):
    """Saved test predictions of the completed main runs, aligned with node indices."""
    runs = []
    for d in sorted(glob.glob(os.path.join(out_dir, info['name'], 'seed_*'))):
        status = (read_json(os.path.join(d, 'status.json'), {}) or {}).get('status')
        split = read_json(os.path.join(d, 'split.json'))
        pred_p, true_p = os.path.join(d, 'test_predictions.npy'), os.path.join(d, 'test_labels.npy')
        if status != 'completed' or not split or not os.path.exists(pred_p) or not os.path.exists(true_p):
            continue
        idx, pred, true = np.asarray(split['idx_test']), np.load(pred_p), np.load(true_p)
        if len(idx) != len(pred) or not (info['y'][idx] == true).all():
            print('  WARNING: {} does not match the data files, skipping'.format(d))
            continue
        runs.append({'idx': idx, 'pred': pred, 'true': true})
    return runs


def prediction_analysis_lines(info, runs):
    C = len(info['classes'])
    title = TITLES[info['name']]
    lines = ['## {}: results from {} saved run(s)'.format(title, len(runs)), '']

    # per-class recall, balanced accuracy and natural-mix accuracy
    recalls = np.array([[(r['pred'][r['true'] == c] == c).mean() for c in range(C)] for r in runs])
    mean_rec = recalls.mean(0)
    balanced = recalls.mean(1)                      # equals test accuracy for class-balanced test sets
    natural = (recalls * info['freq']).sum(1)       # accuracy if test classes followed the natural mix
    lines += ['### Per-class recall and class-mix effect (C, D)', '',
              '| Class | Share of graph | Recall (mean over seeds) |', '| :--- | :---: | :---: |']
    for c in range(C):
        lines.append('| {} | {:.1f}% | {:.3f} |'.format(info['classes'][c], 100 * info['freq'][c], mean_rec[c]))
    lines += ['',
              'Accuracy on our class-balanced test set: {:.2f} +/- {:.2f}'.format(
                  100 * balanced.mean(), 100 * (balanced.std(ddof=1) if len(runs) > 1 else 0.0)),
              'Same model, per-class recall re-weighted to the natural class mix: {:.2f} +/- {:.2f}'.format(
                  100 * natural.mean(), 100 * (natural.std(ddof=1) if len(runs) > 1 else 0.0)),
              'Change from re-weighting: {:+.2f} points'.format(100 * (natural.mean() - balanced.mean())), '']

    # main confusions
    conf = np.zeros((C, C))
    for r in runs:
        for t, p in zip(r['true'], r['pred']):
            conf[t, p] += 1
    off = [(conf[t, p] / conf[t].sum(), t, p) for t in range(C) for p in range(C) if t != p]
    off.sort(reverse=True)
    lines += ['### Largest confusions (share of a true class predicted as another)', '']
    for share, t, p in off[:4]:
        lines.append('- true {} predicted as {}: {:.1f}%'.format(info['classes'][t], info['classes'][p], 100 * share))
    lines.append('')

    # accuracy by degree
    deg = np.concatenate([info['deg'][r['idx']] for r in runs])
    ok = np.concatenate([r['pred'] == r['true'] for r in runs])
    lines += ['### Accuracy by node degree (B), pooled over seeds', '',
              '| Degree | Test nodes | Share of test nodes | Accuracy |', '| :--- | :---: | :---: | :---: |']
    for label, mask in [('0 (isolated)', deg == 0), ('1', deg == 1), ('2 to 3', (deg >= 2) & (deg <= 3)), ('4 or more', deg >= 4)]:
        if mask.sum() > 0:
            lines.append('| {} | {} | {:.1f}% | {:.3f} |'.format(label, int(mask.sum()), 100 * mask.mean(), ok[mask].mean()))
        else:
            lines.append('| {} | 0 | 0.0% | n/a |'.format(label))
    lines.append('')
    return lines


# ---------------------------------------------------------------------------
# Part 2: retraining with protocol changes
# ---------------------------------------------------------------------------
def make_random_test(n, train, val, seed, size=1000):
    rng = np.random.RandomState(seed + 1000)
    excluded = np.zeros(n, dtype=bool)
    excluded[train] = True
    excluded[val] = True
    cand = np.where(~excluded)[0]
    return rng.choice(cand, size=min(size, len(cand)), replace=False)


def train_variant(data, v, seed, hidden, dropout, lr, wd, epochs, patience):
    import torch
    import torch.nn.functional as F
    from Method_GCN import GCN

    torch.manual_seed(seed)
    np.random.seed(seed)
    g, s = data['graph'], data['train_test_val']
    x, y, adj = g['X'], g['y'], g['utility']['A']
    tr, va = s['idx_train'], s['idx_val']
    if v['test'] == 'random':
        te = torch.as_tensor(make_random_test(len(y), tr.numpy(), va.numpy(), seed), dtype=torch.long)
    else:
        te = s['idx_test']

    n_cls = int(y.max()) + 1
    model = GCN(x.shape[1], hidden, n_cls, dropout, n_layers=2)
    if v['wd_mode'] == 'first':
        first_w = model.layers[0].weight
        rest = [p for p in model.parameters() if p is not first_w]
        opt = torch.optim.Adam([{'params': [first_w], 'weight_decay': wd},
                                {'params': rest, 'weight_decay': 0.0}], lr=lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    val_losses, epochs_run = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, adj)[tr], y[tr])
        loss.backward()
        opt.step()
        epochs_run = epoch

        model.eval()
        with torch.no_grad():
            vloss = F.cross_entropy(model(x, adj)[va], y[va]).item()
        val_losses.append(vloss)
        # same rule as the original GCN code: stop when validation loss is above
        # the mean of the previous `patience` epochs
        if v['early_stop'] and epoch > patience and vloss > np.mean(val_losses[-(patience + 1):-1]):
            break

    model.eval()
    with torch.no_grad():
        acc = (model(x, adj)[te].argmax(1) == y[te]).float().mean().item()
    return {'test_acc': acc, 'epochs': epochs_run, 'n_test': int(len(te))}


def run_variants(args):
    from Dataset_Loader_Node_Classification import Dataset_Loader

    for name in args.variant_datasets:
        res_path = os.path.join(args.diag_dir, 'variants_{}.json'.format(name))
        results = read_json(res_path, {}) or {}
        total = len(VARIANTS) * len(args.variant_seeds)
        done = 0
        for seed in args.variant_seeds:
            data = None
            for vname, v in VARIANTS.items():
                done += 1
                key = '{}/seed_{}'.format(vname, seed)
                if key in results:
                    continue
                if data is None:
                    loader = Dataset_Loader(seed=seed, dName=name)
                    loader.dataset_name = name
                    loader.dataset_source_folder_path = os.path.join(args.data_root, name)
                    data = loader.load()
                results[key] = train_variant(data, v, seed, args.hidden, args.dropout,
                                             args.lr, args.wd, args.epochs, args.patience)
                atomic_json(res_path, results)   # saved after every run
                print('[{} {}/{}] {} seed {}: acc {:.4f} ({} epochs)'.format(
                    name, done, total, vname, seed, results[key]['test_acc'], results[key]['epochs']))

    lines = []
    for name in args.variant_datasets:
        results = read_json(os.path.join(args.diag_dir, 'variants_{}.json'.format(name)), {}) or {}
        lines += ['## Protocol variants on {}'.format(TITLES[name]), '',
                  '| Variant | Weight decay | Early stopping | Test set | Accuracy (%) | Epochs | Runs |',
                  '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |']
        for vname, v in VARIANTS.items():
            rs = [r for k, r in results.items() if k.startswith(vname + '/')]
            if not rs:
                continue
            accs = np.array([r['test_acc'] for r in rs]) * 100
            std = accs.std(ddof=1) if len(accs) > 1 else 0.0
            lines.append('| {} | {} | {} | {} | {:.2f} +/- {:.2f} | {:.0f} | {} |'.format(
                vname, 'first layer' if v['wd_mode'] == 'first' else 'all params',
                'yes' if v['early_stop'] else 'no',
                'random 1000' if v['test'] == 'random' else 'class-balanced',
                accs.mean(), std, np.mean([r['epochs'] for r in rs]), len(rs)))
        lines.append('')
    lines += ['Compare: baseline vs wd_first_layer_only (weight decay), baseline vs early_stopping (stopping rule),',
              'baseline vs baseline_random_test (test set composition), and kipf_protocol (all changes together).', '']
    return lines


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    p.add_argument('--data_root', default=os.path.join('data', 'stage_5_data'))
    p.add_argument('--out_dir', default=os.path.join('result', 'stage_5_result'))
    p.add_argument('--run_variants', action='store_true', help='also retrain with protocol variants (part 2)')
    p.add_argument('--variants_only', action='store_true', help='skip part 1')
    p.add_argument('--variant_datasets', nargs='+', default=['citeseer'])
    p.add_argument('--variant_seeds', nargs='+', type=int, default=list(range(42, 52)))
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=10)
    args = p.parse_args()
    for attr in ('out_dir', 'data_root'):
        if not os.path.isabs(getattr(args, attr)):
            setattr(args, attr, os.path.join(_PROJECT_ROOT, getattr(args, attr)))
    args.diag_dir = os.path.join(args.out_dir, 'diagnosis')
    os.makedirs(args.diag_dir, exist_ok=True)

    report = ['# Citeseer diagnosis', '']
    if not args.variants_only:
        infos = []
        for name in args.datasets:
            if not (os.path.isfile(os.path.join(args.data_root, name, 'node'))
                    and os.path.isfile(os.path.join(args.data_root, name, 'link'))):
                print('Skipping {}: node/link files not found in {}'.format(name, args.data_root))
                continue
            print('Parsing {}...'.format(name))
            infos.append(parse_dataset(args.data_root, name))
        if infos:
            report += dataset_stats_lines(infos)
            atomic_json(os.path.join(args.diag_dir, 'dataset_stats.json'),
                        {i['name']: {k: v for k, v in i.items() if k not in ('y', 'deg', 'freq')} for i in infos})
            for info in infos:
                runs = load_runs(args.out_dir, info)
                if runs:
                    report += prediction_analysis_lines(info, runs)
                else:
                    report += ['## {}: no saved runs with split.json and predictions found in {}'.format(
                        TITLES[info['name']], args.out_dir), '']

    if args.run_variants:
        report += run_variants(args)

    text = '\n'.join(report) + '\n'
    atomic_write_text(os.path.join(args.diag_dir, 'citeseer_diagnosis.md'), text)
    print('\n' + text)
    print('Saved to: {}'.format(os.path.join(args.diag_dir, 'citeseer_diagnosis.md')))


if __name__ == '__main__':
    main()