'''
Draws the CNN architectures of the three models (MNIST, ORL, CIFAR-10) into one figure.
Usage: python3 plot_architecture.py   ->  model_architecture.png
'''
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT = os.path.join(ROOT, 'result', 'stage_3_result', 'model_architecture.png')

COL = {'in': '#e8e8e8', 'conv': '#cfe2f3', 'fc': '#fce5cd', 'out': '#d9ead3', 'flat': '#f4f4f4'}

# (title, [(kind, label, shape under box)])
MODELS = [
    ('MNIST  (421,834 parameters)', [
        ('in', 'Input', '1x28x28'),
        ('conv', 'Conv 3x3, 32\nBN, ReLU\nMaxPool 2', '32x14x14'),
        ('conv', 'Conv 3x3, 64\nBN, ReLU\nMaxPool 2', '64x7x7'),
        ('flat', 'Flatten', '3136'),
        ('fc', 'FC 128\nReLU\nDropout 0.3', '128'),
        ('out', 'FC 10', '10 classes')]),
    ('ORL  (2,557,192 parameters)', [
        ('in', 'Input', '1x112x92'),
        ('conv', 'Conv 3x3, 16\nBN, ReLU\nMaxPool 2', '16x56x46'),
        ('conv', 'Conv 3x3, 32\nBN, ReLU\nMaxPool 2', '32x28x23'),
        ('conv', 'Conv 3x3, 64\nBN, ReLU\nMaxPool 2', '64x14x11'),
        ('flat', 'Flatten', '9856'),
        ('fc', 'FC 256\nReLU\nDropout 0.5', '256'),
        ('out', 'FC 40', '40 classes')]),
    ('CIFAR-10  (620,810 parameters)', [
        ('in', 'Input', '3x32x32'),
        ('conv', 'Conv 3x3, 32\nBN, ReLU\nMaxPool 2', '32x16x16'),
        ('conv', 'Conv 3x3, 64\nBN, ReLU\nMaxPool 2', '64x8x8'),
        ('conv', 'Conv 3x3, 128\nBN, ReLU\nMaxPool 2', '128x4x4'),
        ('flat', 'Flatten', '2048'),
        ('fc', 'FC 256\nReLU\nDropout 0.3', '256'),
        ('out', 'FC 10', '10 classes')]),
]

BW, BH, GAP = 1.45, 0.95, 0.45   # box width, height, gap

fig, axes = plt.subplots(3, 1, figsize=(11, 6.6))
for ax, (title, layers) in zip(axes, MODELS):
    ax.set_xlim(-0.1, 7 * (BW + GAP))
    ax.set_ylim(-0.75, BH + 0.55)
    ax.axis('off')
    ax.text(-0.05, BH + 0.25, title, fontsize=11, fontweight='bold', va='center', ha='left')
    for i, (kind, label, shape) in enumerate(layers):
        x = i * (BW + GAP)
        ax.add_patch(FancyBboxPatch((x, 0), BW, BH, boxstyle='round,pad=0.02,rounding_size=0.08',
                                    fc=COL[kind], ec='#444444', lw=1))
        ax.text(x + BW / 2, BH / 2, label, ha='center', va='center', fontsize=8.5)
        ax.text(x + BW / 2, -0.28, shape, ha='center', va='center', fontsize=8, color='#333333')
        if i < len(layers) - 1:
            ax.add_patch(FancyArrowPatch((x + BW + 0.03, BH / 2), (x + BW + GAP - 0.03, BH / 2),
                                         arrowstyle='-|>', mutation_scale=10, color='#444444'))
fig.suptitle('CNN architectures (Conv: kernel 3x3, stride 1, padding 1; MaxPool: 2x2, stride 2; '
             'sizes are channels x height x width)', fontsize=9, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
print('saved', OUT)