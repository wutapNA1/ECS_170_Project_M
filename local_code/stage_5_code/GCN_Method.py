
"""
GCN model with configurable depth.
Architecture:
    H0 = X
    Hk = ReLU(A_hat H(k-1) W(k))  for hidden layers
    Z  = A_hat H(L-1) W(L)
"""

import torch.nn as nn
import torch.nn.functional as F

from GCN_Layer import GraphConvolution


class GCN(nn.Module):
    def __init__(self, in_dim, hid_dim, n_classes, dropout=0.5, n_layers=2):
        super().__init__()

        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")

        self.layers = nn.ModuleList()

        if n_layers == 1:
            self.layers.append(GraphConvolution(in_dim, n_classes))
        else:
            self.layers.append(GraphConvolution(in_dim, hid_dim))

            for _ in range(n_layers - 2):
                self.layers.append(GraphConvolution(hid_dim, hid_dim))

            self.layers.append(GraphConvolution(hid_dim, n_classes))

        self.dropout = dropout
        self.n_layers = n_layers

    def embed(self, x, adj):
        """Return hidden node representations."""

        for i, layer in enumerate(self.layers[:-1]):
            x = F.dropout(x, self.dropout, training=self.training)
            x = F.relu(layer(x, adj))

        return x

    def forward(self, x, adj):
        h = self.embed(x, adj)
        h = F.dropout(h, self.dropout, training=self.training)

        return self.layers[-1](h, adj)
