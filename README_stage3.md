# ECS 170 Project, Stage 3: CNN Image Classification

Convolutional neural networks for three image datasets: MNIST (hand-written digits), ORL (human faces) and CIFAR-10 (colored objects). The code trains one CNN per dataset, reports accuracy, precision, recall and F1 on the testing set, saves learning curves, and runs a configuration study (depth, kernel size, padding, stride, pooling, hidden size, loss function).

## Project structure

```
ECS_170_Project_M/
    local_code/
        base_class/                  template base classes (dataset, method, evaluate)
        stage_3_code/
            Dataset_Loader.py        loads MNIST, ORL, CIFAR pickles
            Method_CNN.py            shared configurable CNN (training and testing loop)
            Method_CNN_MNIST.py      CNN for MNIST (1x28x28, 10 classes)
            Method_CNN_ORL.py        CNN for ORL (1x112x92, 40 classes)
            Method_CNN_CIFAR.py      CNN for CIFAR-10 (3x32x32, 10 classes)
            Evaluate_Metrics.py      accuracy, precision, recall, F1
    script/
        stage_3_script/
            script_cnn.py            entry point
    data/
        stage_3_data/                MNIST, ORL, CIFAR (provided by the instructor)
    result/
        stage_3_result/              created automatically
```

## Requirements

Python 3.8 or newer and these packages:

```
pip install torch numpy scikit-learn matplotlib
```

If `pip` is not found, use `python3 -m pip install ...`. A GPU is optional. The code uses CUDA automatically when it is available.

## Data

Place the three files `MNIST`, `ORL` and `CIFAR` (no file extension) in `data/stage_3_data/`. Each file is a pickle of the form:

```
{'train': [{'image': ..., 'label': ...}, ...], 'test': [...]}
```

Preprocessing done by `Dataset_Loader.py`:
- images are converted to channel-first arrays and scaled to [0, 1]
- ORL keeps one channel only (the three RGB channels are identical)
- ORL labels (1 to 40) are shifted to 0 to 39
- each channel is standardized with the training set mean and standard deviation

## How to run

From the project root:

```
python3 script/stage_3_script/script_cnn.py --quick       # 3 epochs per model, to check the setup
python3 script/stage_3_script/script_cnn.py               # baseline model for each dataset
python3 script/stage_3_script/script_cnn.py --ablation    # full configuration study
```

Options:

| Option | Meaning | Default |
|---|---|---|
| `--datasets` | which datasets to run, e.g. `--datasets MNIST ORL` | `MNIST ORL CIFAR` |
| `--ablation` | run every configuration in the `ABLATIONS` dict | off |
| `--quick` | limit training to 3 epochs | off |
| `--data_dir` | folder containing the data files (keep the trailing slash) | `<root>/data/stage_3_data/` |
| `--out_dir` | folder for results (keep the trailing slash) | `<root>/result/stage_3_result/` |

## Output

Written to `result/stage_3_result/`:
- `<dataset>_<config>_curves.png`: training and testing loss and accuracy per epoch
- `results.csv`: accuracy, precision, recall, F1 and parameter count for every run
- `results.json`: the same numbers plus the full per-epoch history

Precision, recall and F1 are weighted averages over classes.

## Model

Each model is a stack of convolution blocks (Conv2d, BatchNorm, ReLU, 2x2 max pooling) followed by fully connected layers with dropout. The spatial size after a convolution is

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1,$$

where $K$ is the kernel size, $P$ the padding and $S$ the stride. The code computes this itself, so changing a setting never requires editing layer sizes by hand.

Baseline settings (training uses Adam with learning rate $10^{-3}$, weight decay $10^{-4}$, cross-entropy loss, seed 1):

| Setting | MNIST | ORL | CIFAR-10 |
|---|---|---|---|
| Conv channels | 32, 64 | 16, 32, 64 | 32, 64, 128 |
| Kernel, padding, stride | 3, 1, 1 | 3, 1, 1 | 3, 1, 1 |
| Hidden layer | 128 | 256 | 256 |
| Dropout | 0.3 | 0.5 | 0.3 |
| Epochs | 10 | 40 | 20 |
| Batch size | 64 | 32 | 64 |

## Changing the configuration

Every dataset class accepts keyword overrides, so a custom experiment is a single call:

```python
from Method_CNN_MNIST import Method_CNN_MNIST

model = Method_CNN_MNIST(kernel_size=5, padding=2, pool='avg', loss='smooth')
```

Available options: `conv_channels`, `kernel_size`, `padding`, `stride`, `pool` (`'max'`, `'avg'` or `None`), `pool_size`, `batch_norm`, `hidden_dims`, `dropout`, `loss` (`'ce'`, `'mse'` or `'smooth'`), `lr`, `weight_decay`, `epochs`, `batch_size`, `seed`.

To add an ablation to the study, add an entry to the `ABLATIONS` dict in `script_cnn.py`.

## Troubleshooting

- `ModuleNotFoundError: No module named 'Dataset_Loader'`: the path at the top of `script_cnn.py` does not point at `local_code/stage_3_code`.
- `FileNotFoundError` for a data file: check `data/stage_3_data/` or pass `--data_dir` with a trailing slash.
- `pip: command not found`: use `python3 -m pip install ...`.