## **ECS 170**

## **Artificial Intelligence**

Fall 2026

## *Course Project: Stage 5 Report*

### Team Information

| Team Name: ENTER TEAM NAME | | |
| :---: | :---: | :---: |
| Student 1: Randy Wu | Student 1: ID | Student 1: Email |
| Student 2: Name | Student 2: ID | Student 2: Email |

(Delete or add rows to match your team size.)

---

## **Section 1: Task Description**

This stage studies graph neural networks (GNNs) on citation networks. We implement a Graph Convolutional Network (GCN) from scratch and use it for two purposes: (1) **graph embedding**, where each node is mapped to a low-dimensional vector that mixes its own features with those of its neighbors, and (2) **semi-supervised node classification**, where the model predicts the research topic of each paper (node) after seeing the labels of only 20 nodes per class. The task is run on three datasets: Cora, Citeseer, and Pubmed.

## **Section 2: Model Description**

We use a two-layer GCN. Let $A \in \{0,1\}^{N \times N}$ be the symmetrized adjacency matrix, $\tilde{A} = A + I$ the adjacency with self-loops, and $\tilde{D}$ its degree matrix. The normalized propagation matrix is

$$\hat{A} = \tilde{D}^{-1/2}\,\tilde{A}\,\tilde{D}^{-1/2}.$$

With node feature matrix $X \in \mathbb{R}^{N \times F}$, the model is

$$H = \mathrm{ReLU}\!\left(\hat{A}\,X\,W^{(0)} + b^{(0)}\right), \qquad Z = \hat{A}\,H\,W^{(1)} + b^{(1)}, \qquad \hat{Y} = \mathrm{softmax}(Z),$$

where $W^{(0)} \in \mathbb{R}^{F \times 16}$, $W^{(1)} \in \mathbb{R}^{16 \times C}$, and $C$ is the number of classes. Dropout is applied to the input of each layer. The hidden representation $H \in \mathbb{R}^{N \times 16}$ is the **graph embedding** of the nodes (saved as `embeddings.npy`).

```mermaid
flowchart LR
    X["Node features X (N x F)"] --> D1["Dropout p=0.5"]
    D1 --> G1["GCN layer 1: A_hat X W0 + b0 (F to 16)"]
    G1 --> R["ReLU = embedding H (N x 16)"]
    R --> D2["Dropout p=0.5"]
    D2 --> G2["GCN layer 2: A_hat H W1 + b1 (16 to C)"]
    G2 --> S["Softmax"]
    S --> Y["Class probabilities (N x C)"]
    A["A_hat (N x N, sparse)"] --> G1
    A --> G2
```

Training minimizes the cross-entropy loss over the labeled training nodes $\mathcal{V}_{\text{train}}$:

$$\mathcal{L} = -\frac{1}{|\mathcal{V}_{\text{train}}|}\sum_{i \in \mathcal{V}_{\text{train}}} \log \hat{Y}_{i,\,y_i}.$$

All nodes (including unlabeled and test nodes) take part in the forward pass through $\hat{A}$, but only training labels contribute to the loss.

## **Section 3: Experiment Settings**

### **3.1 Dataset Description**

Each dataset is a directed citation graph given as a node file (`<id> <features> <label>`) and a link file (`A B`, meaning B points to A).

| Dataset | Nodes | Features | Classes | Links (directed) |
| :--- | ---: | ---: | ---: | ---: |
| Cora | 2,708 | 1,433 | 7 | 5,429 |
| Citeseer | 3,312 | 3,703 | 6 | 4,715 |
| Pubmed | 19,717 | 500 | 3 | 44,324 |

**Train/test partition.** For each dataset we randomly sample a class-balanced split. Training and testing nodes never overlap.

| Dataset | Train nodes per class | Total train | Test nodes per class | Total test |
| :--- | ---: | ---: | ---: | ---: |
| Cora | 20 | 140 | 150 | 1,050 |
| Citeseer | 20 | 120 | 200 | 1,200 |
| Pubmed | 20 | 60 | 200 | 600 |

A further 500 random nodes are held out as a validation set. They are used only for monitoring in the learning curves and are not used for training, early stopping, or model selection. The split is determined by the random seed, so each of the five seeds uses a different split.

**Preprocessing.** (1) Links are symmetrized to make the graph undirected and duplicate links are removed; links pointing to unknown node IDs would be skipped. (2) Self-loops are added and $\hat{A}$ is computed as above. (3) Feature rows are normalized to sum to 1.

### **3.2 Detailed Experimental Setups**

The same settings are used for all three datasets.

| Setting | Value |
| :--- | :--- |
| Depth | 2 graph convolution layers |
| Hidden dimension | 16 |
| Layer dimensions | Cora: 1433 to 16 to 7; Citeseer: 3703 to 16 to 6; Pubmed: 500 to 16 to 3 |
| Trainable parameters | Cora: 23,063; Citeseer: 59,366; Pubmed: 8,067 |
| Activation | ReLU (hidden layer) |
| Dropout | 0.5 (before each layer) |
| Weight initialization | Glorot (Xavier) uniform; biases initialized to zero |
| Optimizer | Adam, learning rate $0.01$, weight decay $5\times10^{-4}$ |
| Loss | Cross-entropy on training nodes |
| Epochs | 200 (full-batch, one gradient step per epoch) |
| Random seeds | 42, 43, 44, 45, 46 (different split and initialization per seed) |

### **3.3 Evaluation Metrics**

For each class $c$, let $TP_c$, $FP_c$, $FN_c$ be the true positives, false positives, and false negatives on the test set.

$$\text{Accuracy} = \frac{1}{N_{\text{test}}}\sum_{i} \mathbb{1}[\hat{y}_i = y_i], \qquad \text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c},$$

$$F1_c = \frac{2\,\text{Precision}_c\,\text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}.$$

Precision, recall, and F1 are **macro-averaged** over the $C$ classes. Because every class has the same number of test nodes, macro recall is mathematically equal to accuracy. Results are reported as mean $\pm$ sample standard deviation ($n-1$ in the denominator) over the 5 seeds.

### **3.4 Source Code**

Code link: **ENTER GITHUB LINK HERE**

| File | Purpose |
| :--- | :--- |
| `local_code/stage_5_code/Dataset_Loader_Node_Classification.py` | Loads the data, builds $\hat{A}$, creates the class-balanced split |
| `local_code/stage_5_code/GCN_Layer.py` | One graph convolution layer |
| `local_code/stage_5_code/Method_GCN.py` | Two-layer GCN model |
| `local_code/stage_5_code/Trainer_GCN.py` | Training, checkpointing, evaluation, plotting |
| `local_code/stage_5_code/Safe_IO.py` | Crash-safe (atomic) file writing |
| `script/stage_5_script/run_GCN.py` | Runs all datasets and seeds, saves results |
| `script/stage_5_script/GCN_aggregate_results.py` | Mean and standard deviation over seeds, tables, plots |

To reproduce: run `run_GCN.py`, then `GCN_aggregate_results.py`. Results are written to `result/stage_5_result/`.

### **3.5 Training Convergence Plot**

Each figure shows loss (left) and accuracy (right) against the training epoch, averaged over 5 seeds, with the shaded band showing one standard deviation.

**Cora**

![Cora learning curves](result/stage_5_result/aggregate/cora_mean_learning_curves.png)

**Citeseer**

![Citeseer learning curves](result/stage_5_result/aggregate/citeseer_mean_learning_curves.png)

**Pubmed**

![Pubmed learning curves](result/stage_5_result/aggregate/pubmed_mean_learning_curves.png)

The training loss decreases steadily on all three datasets as gradient descent proceeds. For example, with seed 42 it falls from 1.94 to 0.27 on Cora, from 1.79 to 0.34 on Citeseer, and from 1.09 to 0.16 on Pubmed over 200 epochs. Training accuracy reaches roughly 98% to 100% by the end. The test loss also keeps decreasing slowly, while test accuracy levels off after about 100 to 120 epochs.

### **3.6 Model Performance**

Test-set performance, mean $\pm$ sample standard deviation over 5 seeds (values in %):

| Dataset | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| :--- | :---: | :---: | :---: | :---: |
| Cora | $81.07 \pm 0.59$ | $81.59 \pm 0.73$ | $81.07 \pm 0.59$ | $80.99 \pm 0.65$ |
| Citeseer | $64.80 \pm 1.28$ | $64.59 \pm 1.66$ | $64.80 \pm 1.28$ | $63.96 \pm 1.33$ |
| Pubmed | $77.80 \pm 3.70$ | $78.14 \pm 3.47$ | $77.80 \pm 3.70$ | $77.49 \pm 3.96$ |

(Macro recall equals accuracy because the test sets are class-balanced. Per-class precision, recall, and F1 averaged over the 5 seeds are in `result/stage_5_result/aggregate/per_class_summary.csv`. The weakest class is Citeseer's AI class, with precision 0.54, recall 0.35, and F1 0.42.)

Per-seed test accuracy:

| Dataset | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cora | 80.67 | 81.05 | 80.76 | 80.76 | 82.10 |
| Citeseer | 64.83 | 62.67 | 65.00 | 65.50 | 66.00 |
| Pubmed | 75.17 | 78.33 | 75.17 | 76.33 | 84.00 |

**Comparison with published results.** The table below compares our test accuracy (%) with the results reported by Kipf and Welling (2017) for the same three datasets.

| Method | Citeseer | Cora | Pubmed |
| :--- | :---: | :---: | :---: |
| DeepWalk | 43.2 | 67.2 | 65.3 |
| ICA | 69.1 | 75.1 | 73.9 |
| Planetoid | 64.7 | 75.7 | 77.2 |
| GCN, fixed split (published) | 70.3 | 81.5 | 79.0 |
| GCN, random splits (published) | $67.9 \pm 0.5$ | $80.1 \pm 0.5$ | $78.9 \pm 0.7$ |
| **GCN, ours (5 random class-balanced splits)** | $64.80 \pm 1.28$ | $81.07 \pm 0.59$ | $77.80 \pm 3.70$ |
| GCN, ours, published protocol (1000 random test nodes, first-layer weight decay, early stopping) | $68.04 \pm 1.79$ | not run | not run |

Our Cora result matches the published GCN range and is well above the non-GCN baselines, our Pubmed result is about 1 point below the published GCN, and our Citeseer result is about 3 points below the published random-split GCN. The Citeseer gap is mainly due to our class-balanced test set: the AI class is only 7.5% of the nodes and the hardest to classify (mean recall 0.35), yet it makes up 1/6 of our test nodes. Re-weighting class recalls to the natural class mix raises our Citeseer accuracy from 64.80% to $68.15 \pm 1.47$%, and rerunning with the published protocol (1000 random test nodes, first-layer weight decay, early stopping) gave $68.04 \pm 1.79$%, both close to the published $67.9 \pm 0.5$%, although we cannot separate the effects of the three protocol changes, and the remaining gap to the published fixed-split result (70.3%) is unexplained. Citeseer is also the hardest dataset structurally, with the lowest edge homophily (0.74, against 0.81 for Cora and 0.80 for Pubmed) and the lowest mean degree (2.74), and on every dataset accuracy rises with node degree. Pubmed has only 60 training nodes and the largest variance across seeds (75.17% to 84.00%), so its mean should be read with its standard deviation.

### **3.7 Ablation Studies**

We changed one factor at a time from the default model (2 layers, hidden size 16, dropout 0.5) and kept everything else fixed (Adam, learning rate $0.01$, weight decay $5\times10^{-4}$, 200 epochs). Each configuration was run with the same 5 seeds as the main experiment, so for a given seed all configurations use the identical train/test split and the comparison is controlled. The default row reproduces the main results exactly.

Test accuracy (%), mean $\pm$ sample standard deviation over 5 seeds:

| Configuration | Cora | Citeseer | Pubmed |
| :--- | :---: | :---: | :---: |
| Default (2 layers, hidden 16, dropout 0.5) | $81.07 \pm 0.59$ | $64.80 \pm 1.28$ | $77.80 \pm 3.70$ |
| Hidden 8 | $78.80 \pm 1.12$ | $64.75 \pm 1.85$ | $77.33 \pm 3.73$ |
| Hidden 32 | $80.86 \pm 0.96$ | $65.58 \pm 2.11$ | $77.97 \pm 4.09$ |
| Hidden 64 | $80.80 \pm 0.56$ | $65.18 \pm 1.79$ | $77.23 \pm 3.90$ |
| 1 layer | $75.47 \pm 1.62$ | $64.00 \pm 0.89$ | $74.30 \pm 2.98$ |
| 3 layers | $78.19 \pm 1.08$ | $61.58 \pm 2.33$ | $76.30 \pm 4.48$ |
| Dropout 0.0 | $80.44 \pm 0.62$ | $65.18 \pm 1.58$ | $77.63 \pm 3.63$ |
| Dropout 0.8 | $81.39 \pm 0.87$ | $64.95 \pm 2.01$ | $78.50 \pm 3.52$ |

Macro F1 for every configuration follows accuracy closely (see `result/stage_5_result/ablation/ablation_aggregate.csv`).

![Ablation plot](result/stage_5_result/ablation/ablation_plot.png)

**Findings.** Depth matters most: two layers is best on all three datasets, a single layer is clearly worse on Cora (75.47% vs 81.07%) and Pubmed (74.30% vs 77.80%), and three layers hurts Cora (78.19%) and Citeseer (61.58%), possibly from over-smoothing, which we did not test. Hidden size barely matters from 16 up, since sizes 16, 32, and 64 are within about one standard deviation of each other on every dataset, and size 8 is worse only on Cora (78.80%). Dropout has little effect, with all values within about one standard deviation of the default, so we claim no real difference. Pubmed is the noisiest dataset: its standard deviation (about 3 to 4.5 points) is as large as any difference between configurations, so its conclusions are weaker.
 
**Caveat.** The standard deviations mostly reflect variation between splits. All configurations share the same splits per seed, so differences between rows are more reliable than the standard deviations suggest, but we ran no significance test. The default hyperparameters were fixed beforehand, not chosen from these test-set numbers.