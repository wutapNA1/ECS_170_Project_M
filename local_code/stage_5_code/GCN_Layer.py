'''
Single graph convolution layer:  H' = A_hat H W + b
'''

import torch
import torch.nn as nn


class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        nn.init.xavier_uniform_(self.weight)  # Glorot initialization

    def forward(self, x, adj):
        support = x @ self.weight             # H W
        out = torch.sparse.mm(adj, support)   # A_hat (H W)
        return out + self.bias if self.bias is not None else out