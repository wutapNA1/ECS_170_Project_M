# Citeseer diagnosis

## A. Dataset statistics

| Statistic | Cora | Citeseer | Pubmed |
| :--- | :---: | :---: | :---: |
| Nodes | 2708 | 3312 | 19717 |
| Features | 1433 | 3703 | 500 |
| Classes | 7 | 6 | 3 |
| Link lines in file | 5429 | 4715 | 44324 |
| Links with unknown node id | 0 | 0 | 0 |
| Self loops | 0 | 124 | 0 |
| Unique undirected edges | 5278 | 4536 | 44324 |
| Mean degree | 3.90 | 2.74 | 4.50 |
| Isolated nodes (degree 0) | 0 (0.0%) | 48 (1.4%) | 0 (0.0%) |
| Edge homophily (same-label edges) | 0.810 | 0.738 | 0.802 |
| Nodes with all-zero features | 0 | 0 | 0 |

Class distribution (fraction of nodes):

- Cora: Case_Based 11.0%, Genetic_Algorithms 15.4%, Neural_Networks 30.2%, Probabilistic_Methods 15.7%, Reinforcement_Learning 8.0%, Rule_Learning 6.6%, Theory 13.0%
- Citeseer: AI 7.5%, Agents 18.0%, DB 21.2%, HCI 15.3%, IR 20.2%, ML 17.8%
- Pubmed: 0 20.8%, 1 39.3%, 2 39.9%

## Cora: results from 5 saved run(s)

### Per-class recall and class-mix effect (C, D)

| Class | Share of graph | Recall (mean over seeds) |
| :--- | :---: | :---: |
| Case_Based | 11.0% | 0.779 |
| Genetic_Algorithms | 15.4% | 0.949 |
| Neural_Networks | 30.2% | 0.717 |
| Probabilistic_Methods | 15.7% | 0.844 |
| Reinforcement_Learning | 8.0% | 0.889 |
| Rule_Learning | 6.6% | 0.812 |
| Theory | 13.0% | 0.684 |

Accuracy on our class-balanced test set: 81.07 +/- 0.59
Same model, per-class recall re-weighted to the natural class mix: 79.56 +/- 1.22
Change from re-weighting: -1.51 points

### Largest confusions (share of a true class predicted as another)

- true Rule_Learning predicted as Theory: 10.8%
- true Theory predicted as Rule_Learning: 10.5%
- true Neural_Networks predicted as Probabilistic_Methods: 10.3%
- true Case_Based predicted as Rule_Learning: 8.0%

### Accuracy by node degree (B), pooled over seeds

| Degree | Test nodes | Share of test nodes | Accuracy |
| :--- | :---: | :---: | :---: |
| 0 (isolated) | 0 | 0.0% | n/a |
| 1 | 879 | 16.7% | 0.744 |
| 2 to 3 | 2183 | 41.6% | 0.809 |
| 4 or more | 2188 | 41.7% | 0.839 |

## Citeseer: results from 5 saved run(s)

### Per-class recall and class-mix effect (C, D)

| Class | Share of graph | Recall (mean over seeds) |
| :--- | :---: | :---: |
| AI | 7.5% | 0.350 |
| Agents | 18.0% | 0.789 |
| DB | 21.2% | 0.719 |
| HCI | 15.3% | 0.721 |
| IR | 20.2% | 0.734 |
| ML | 17.8% | 0.575 |

Accuracy on our class-balanced test set: 64.80 +/- 1.28
Same model, per-class recall re-weighted to the natural class mix: 68.15 +/- 1.47
Change from re-weighting: +3.35 points

### Largest confusions (share of a true class predicted as another)

- true AI predicted as ML: 25.1%
- true AI predicted as Agents: 17.4%
- true ML predicted as AI: 13.6%
- true DB predicted as IR: 12.9%

### Accuracy by node degree (B), pooled over seeds

| Degree | Test nodes | Share of test nodes | Accuracy |
| :--- | :---: | :---: | :---: |
| 0 (isolated) | 98 | 1.6% | 0.561 |
| 1 | 2438 | 40.6% | 0.590 |
| 2 to 3 | 2233 | 37.2% | 0.674 |
| 4 or more | 1231 | 20.5% | 0.723 |

## Pubmed: results from 5 saved run(s)

### Per-class recall and class-mix effect (C, D)

| Class | Share of graph | Recall (mean over seeds) |
| :--- | :---: | :---: |
| 0 | 20.8% | 0.794 |
| 1 | 39.3% | 0.857 |
| 2 | 39.9% | 0.683 |

Accuracy on our class-balanced test set: 77.80 +/- 3.70
Same model, per-class recall re-weighted to the natural class mix: 77.44 +/- 3.77
Change from re-weighting: -0.36 points

### Largest confusions (share of a true class predicted as another)

- true 2 predicted as 1: 21.2%
- true 0 predicted as 2: 12.9%
- true 2 predicted as 0: 10.5%
- true 0 predicted as 1: 7.7%

### Accuracy by node degree (B), pooled over seeds

| Degree | Test nodes | Share of test nodes | Accuracy |
| :--- | :---: | :---: | :---: |
| 0 (isolated) | 0 | 0.0% | n/a |
| 1 | 1386 | 46.2% | 0.758 |
| 2 to 3 | 753 | 25.1% | 0.788 |
| 4 or more | 861 | 28.7% | 0.803 |

