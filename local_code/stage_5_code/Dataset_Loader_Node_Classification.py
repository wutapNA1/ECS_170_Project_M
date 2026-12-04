'''
Concrete IO class for a specific dataset
(updated: class-balanced random train/test split following the stage 5 readme)
'''

from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp

# (training nodes per class, testing nodes per class) from the dataset readme
SPLIT_CFG = {
    'cora': (20, 150),       # 7 classes -> 140 train, 1050 test
    'citeseer': (20, 200),   # 6 classes -> 120 train, 1200 test
    'pubmed': (20, 200),     # 3 classes -> 60 train, 600 test
}
N_VAL = 500  # optional validation nodes, sampled from the remaining nodes


class Dataset_Loader(dataset):
    data = None
    dataset_name = None
    # 'balanced': class-balanced test set (assignment protocol, default)
    # 'random':   random test nodes with the natural class mix (published GCN protocol)
    test_mode = 'balanced'
    random_test_size = 1000

    def __init__(self, seed=None, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)
        self.seed = 42 if seed is None else seed

    def adj_normalize(self, mx):
        """symmetric normalization D^{-1/2} M D^{-1/2}"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        return r_mat_inv.dot(mx).dot(r_mat_inv)

    def feature_normalize(self, mx):
        """row-normalize the feature matrix"""
        rowsum = np.array(mx.sum(1)).flatten()
        r_inv = np.zeros_like(rowsum)
        nz = rowsum != 0
        r_inv[nz] = 1.0 / rowsum[nz]
        return sp.diags(r_inv).dot(mx)

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape).coalesce()

    def encode_onehot(self, labels):
        classes = sorted(set(labels))  # sorted -> deterministic label ids
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        onehot_labels = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return onehot_labels

    def split(self, labels):
        """Class-balanced random split: n_train and n_test nodes per class."""
        n_tr, n_te = SPLIT_CFG[self.dataset_name]
        rng = np.random.RandomState(self.seed)
        train, test = [], []
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            train.extend(idx[:n_tr])
            if self.test_mode != 'random':
                test.extend(idx[n_tr:n_tr + n_te])
        if self.test_mode == 'random':
            # published protocol: N_VAL validation nodes and random_test_size test nodes drawn
            # at random from all non-training nodes (natural class mix)
            train_set = set(int(i) for i in train)
            rest = np.array([i for i in range(len(labels)) if i not in train_set])
            rng.shuffle(rest)
            val = rest[:N_VAL]
            test = rest[N_VAL:N_VAL + self.random_test_size]
            return (torch.LongTensor(train), torch.LongTensor(test), torch.LongTensor(val))
        used = set(train) | set(test)
        rest = np.array([i for i in range(len(labels)) if i not in used])
        rng.shuffle(rest)
        val = rest[:N_VAL]
        return (torch.LongTensor(train), torch.LongTensor(test), torch.LongTensor(val))

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # load node data from file: <node_id> <features> <label>
        idx_features_labels = np.genfromtxt("{}/node".format(self.dataset_source_folder_path), dtype=np.dtype(str))
        features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
        features = self.feature_normalize(features)
        onehot_labels = self.encode_onehot(idx_features_labels[:, -1])

        # load link data from file and build graph
        idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        # drop links that point to node ids missing in the node file
        keep = np.array([(a in idx_map and b in idx_map) for a, b in edges_unordered])
        if not keep.all():
            print('Skipping {} links with unknown node ids'.format((~keep).sum()))
        edges_unordered = edges_unordered[keep]
        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        n = onehot_labels.shape[0]
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(n, n), dtype=np.float32)
        # symmetrize (undirected graph for GCN) and keep binary weights
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        norm_adj = self.adj_normalize(adj + sp.eye(n))

        # convert to pytorch tensors
        features = torch.FloatTensor(np.array(features.todense()))
        labels_np = np.where(onehot_labels)[1]
        labels = torch.LongTensor(labels_np)
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        idx_train, idx_test, idx_val = self.split(labels_np)
        print('train: {} | test: {} | val: {}'.format(len(idx_train), len(idx_test), len(idx_val)))

        train_test_val = {'idx_train': idx_train, 'idx_test': idx_test, 'idx_val': idx_val}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels,
                 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        return {'graph': graph, 'train_test_val': train_test_val}