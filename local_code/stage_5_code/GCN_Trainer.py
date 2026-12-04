'''
Training, evaluation and plotting for the GCN.

Crash safety:
  - every epoch is appended to log.jsonl and fsynced
  - a checkpoint (model, optimizer, epoch, history) is written atomically every
    `ckpt_every` epochs and again in a `finally` block on any exit
  - fit(resume=True) continues from the last checkpoint
'''

import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Safe_IO import (atomic_json, atomic_torch_save, atomic_np_save,
                     append_jsonl, read_json)

HIST_KEYS = ['train_loss', 'val_loss', 'test_loss', 'train_acc', 'val_acc', 'test_acc']


def plot_learning_curves(hist, path, title=''):
    """Works from any (even partial) history dict, e.g. one loaded after a crash."""
    ep = range(1, len(hist['train_loss']) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, lab in [('train_loss', 'Train'), ('val_loss', 'Validation'), ('test_loss', 'Test')]:
        ax[0].plot(ep, hist[k], label=lab)
    for k, lab in [('train_acc', 'Train'), ('val_acc', 'Validation'), ('test_acc', 'Test')]:
        ax[1].plot(ep, hist[k], label=lab)
    ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Cross-entropy loss'); ax[0].set_title(title + ' loss')
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy'); ax[1].set_title(title + ' accuracy')
    ax[0].legend(); ax[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


class Trainer:
    def __init__(self, model, data, out_dir, lr=0.01, weight_decay=5e-4,
                 epochs=200, ckpt_every=10, device=None, verbose=True,
                 wd_mode='all', early_stop=False, patience=10, run_info=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = model.to(self.device)
        g, s = data['graph'], data['train_test_val']
        self.x = g['X'].to(self.device)
        self.y = g['y'].to(self.device)
        self.adj = g['utility']['A'].to(self.device)
        self.idx = {k: s['idx_' + k].to(self.device) for k in ['train', 'val', 'test']}
        if wd_mode == 'first':
            # original GCN: L2 regularization only on the first layer weight matrix
            first_w = model.layers[0].weight
            rest = [p for p in model.parameters() if p is not first_w]
            self.opt = torch.optim.Adam([{'params': [first_w], 'weight_decay': weight_decay},
                                         {'params': rest, 'weight_decay': 0.0}], lr=lr)
        else:  # 'all': weight decay on every parameter (our default)
            self.opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.epochs, self.ckpt_every, self.verbose = epochs, ckpt_every, verbose
        self.early_stop, self.patience, self.stopped = early_stop, patience, False
        self.run_info = run_info or {}
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, 'log.jsonl')
        self.ckpt_path = os.path.join(out_dir, 'checkpoint.pt')
        self.hist_path = os.path.join(out_dir, 'history.json')
        self.hist = {k: [] for k in HIST_KEYS}

    # ---- checkpointing ---------------------------------------------------
    def _save_ckpt(self):
        atomic_torch_save({'model': self.model.state_dict(),
                           'opt': self.opt.state_dict(),
                           'epoch': len(self.hist['train_loss']),
                           'stopped': self.stopped,
                           'hist': self.hist}, self.ckpt_path)
        atomic_json(self.hist_path, self.hist)

    def _clear_run_files(self):
        """Remove stale checkpoint and epoch log so a fresh run never mixes with an old one."""
        for path in (self.ckpt_path, self.log_path):
            if os.path.exists(path):
                os.remove(path)
        return 0

    def _try_resume(self):
        if not os.path.exists(self.ckpt_path):
            return 0
        ck = torch.load(self.ckpt_path, map_location=self.device)
        # checkpoints from the earlier two-layer model used the names gc1 / gc2
        state = {}
        for k, v in ck['model'].items():
            for old, new in (('gc1.', 'layers.0.'), ('gc2.', 'layers.1.')):
                if k.startswith(old):
                    k = new + k[len(old):]
                    break
            state[k] = v
        own = self.model.state_dict()
        compatible = (set(state) == set(own)
                      and all(state[k].shape == own[k].shape for k in own)
                      and len(ck['opt']['param_groups']) == len(self.opt.param_groups))
        if not compatible:
            print('Checkpoint does not match this model or optimizer setup; starting from scratch.')
            return self._clear_run_files()
        self.model.load_state_dict(state)
        self.opt.load_state_dict(ck['opt'])
        self.hist = ck['hist']
        self.stopped = ck.get('stopped', False)
        # rewrite the epoch log so it matches the checkpoint exactly
        if os.path.exists(self.log_path):
            os.remove(self.log_path)
        for i in range(ck['epoch']):
            append_jsonl(self.log_path, {'epoch': i + 1, **{k: self.hist[k][i] for k in HIST_KEYS}})
        print('Resumed from checkpoint at epoch {}'.format(ck['epoch']))
        return ck['epoch']

    # ---- training --------------------------------------------------------
    @staticmethod
    def _acc(logits, y):
        return (logits.argmax(1) == y).float().mean().item()

    def fit(self, resume=True):
        start = self._try_resume() if resume else self._clear_run_files()
        if self.stopped:  # early stopping already triggered in an earlier attempt
            return self.hist
        try:
            for epoch in range(start + 1, self.epochs + 1):
                self.model.train()
                self.opt.zero_grad()
                loss = F.cross_entropy(self.model(self.x, self.adj)[self.idx['train']],
                                       self.y[self.idx['train']])
                if not torch.isfinite(loss):
                    # raise BEFORE the update so saved weights stay valid
                    raise FloatingPointError('Non-finite loss at epoch {}'.format(epoch))
                loss.backward()
                self.opt.step()

                self.model.eval()
                with torch.no_grad():
                    out = self.model(self.x, self.adj)
                    rec = {}
                    for name in ['train', 'val', 'test']:
                        i = self.idx[name]
                        rec[name + '_loss'] = F.cross_entropy(out[i], self.y[i]).item()
                        rec[name + '_acc'] = self._acc(out[i], self.y[i])
                for k in HIST_KEYS:
                    self.hist[k].append(rec[k])
                append_jsonl(self.log_path, {'epoch': epoch, **rec})

                if self.verbose and (epoch == 1 or epoch % 20 == 0):
                    print('Epoch {:3d} | train loss {:.4f} acc {:.4f} | test loss {:.4f} acc {:.4f}'.format(
                        epoch, rec['train_loss'], rec['train_acc'], rec['test_loss'], rec['test_acc']))
                # original GCN rule: stop when the validation loss is above the mean of the
                # previous `patience` epochs
                if (self.early_stop and epoch > self.patience and
                        self.hist['val_loss'][-1] > np.mean(self.hist['val_loss'][-(self.patience + 1):-1])):
                    self.stopped = True
                    print('Early stopping at epoch {}'.format(epoch))
                    break
                if epoch % self.ckpt_every == 0:
                    self._save_ckpt()
        finally:
            # runs on normal exit, exceptions, Ctrl+C and SIGTERM
            try:
                self._save_ckpt()
            except Exception as e:
                print('WARNING: final checkpoint failed:', e)
        return self.hist

    # ---- evaluation ------------------------------------------------------
    def evaluate_and_save(self):
        self.model.eval()
        te = self.idx['test']
        with torch.no_grad():
            pred = self.model(self.x, self.adj)[te].argmax(1).cpu().numpy()
            emb = self.model.embed(self.x, self.adj).cpu().numpy()
        true = self.y[te].cpu().numpy()

        metrics = {'test_accuracy': float((pred == true).mean()),
                   'epochs_trained': len(self.hist['train_loss']),
                   'stopped_early': bool(self.stopped)}
        # accuracy if the test classes followed the natural class mix of the whole graph
        y_all = self.y.cpu().numpy()
        freq = np.bincount(y_all) / len(y_all)
        present = [c for c in range(len(freq)) if (true == c).any()]
        rec = np.array([(pred[true == c] == c).mean() for c in present])
        w = freq[present] / freq[present].sum()
        metrics['test_accuracy_natural_mix'] = float((rec * w).sum())
        metrics.update(self.run_info)
        try:
            from sklearn.metrics import classification_report, f1_score
            metrics['macro_f1'] = float(f1_score(true, pred, average='macro'))
            metrics['per_class'] = classification_report(true, pred, output_dict=True, digits=4)
        except ImportError:
            pass

        atomic_json(os.path.join(self.out_dir, 'metrics.json'), metrics)
        atomic_np_save(os.path.join(self.out_dir, 'embeddings.npy'), emb)
        atomic_np_save(os.path.join(self.out_dir, 'test_predictions.npy'), pred)
        atomic_np_save(os.path.join(self.out_dir, 'test_labels.npy'), true)
        atomic_torch_save(self.model.state_dict(), os.path.join(self.out_dir, 'final_model.pt'))
        print('Test accuracy: {:.4f}'.format(metrics['test_accuracy']))
        return metrics