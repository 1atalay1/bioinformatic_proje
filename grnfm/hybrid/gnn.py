"""Hybrid model: foundation-model gene embeddings + classical GRN priors in a graph neural network (Bilge's part).

Task: supervised *link prediction* for TF -> target edges.

Nodes      genes; features = [FM embedding (scGPT-/Geneformer-style) , expression statistics]
Prior graph  undirected k-nearest-neighbour graph built from the *unsupervised* consensus of classical scores
             (GENIE3 / GRNBoost2 / Pearson) -- no reference-network information enters the graph
Encoder    two GCN layers  h <- ReLU(A_hat h W)       (dense implementation, no torch-geometric needed)
Decoder    score(i -> j) = MLP([ z_src(i) | z_tgt(j) | z_src(i) * z_tgt(j) | edge-prior features(i, j) ])
           where the edge-prior features are the rank-normalised scores of the classical methods (Pearson, MI,
           GENIE3, GRNBoost2) for that pair, plus - if ``hybrid.fm_edge_priors`` lists them in the config - the
           foundation-model read-outs (attention / perturbation).  The shipped results use the classical ones only.

Evaluation: LEAVE-FAMILY-OUT transfer.  Within one replicate index (= one pretrained foundation-model fold, so all
embeddings live in the same space) the network is trained on the labelled graphs of the OTHER network families
and applied to the held-out family.  Gene identities differ between families, hence the model cannot memorise
node-level label statistics (a pair-level cross-validation does exactly that on 5-19-gene networks and is biased
against the true edges: when a true edge is held out the training labels of its target look "emptier").  The six
synthetic networks reuse the gene NAMES g1, g2, ... (50-90% of their edges have the same names in another synthetic
network), but the mini models' tokens are family-specific ("LI/g1" != "LL/g1", ``pretrain.build_vocab``) and the GNN
never sees names, so no identity is shared.  On the REAL data one gene is one token in every data set and the
reference networks are shared; ``scripts/run_official_gnn.py`` therefore uses gene-disjoint folds.
Variants (ablation): ``prior_only`` (edge features, no embeddings), ``fm_only`` (embeddings, no edge features,
no graph), ``gnn_graph_only`` (embeddings + prior graph), ``hybrid`` (everything).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evaluation.metrics import rank_normalise


def build_prior_graph(score_mats: list[np.ndarray], tf_idx: np.ndarray, n_genes: int, k: int = 4) -> np.ndarray:
    """Symmetric normalised adjacency of a kNN graph from the mean rank of several (TF x gene) score matrices."""
    # a TF is never scored against itself, so its own column is left out of the ranking
    mask = np.ones((len(tf_idx), n_genes), dtype=bool)
    for a, t in enumerate(tf_idx):
        mask[a, t] = False
    # consensus = mean rank over the classical methods; ranks make methods with different scales comparable
    R = np.mean([rank_normalise(S, mask) for S in score_mats], axis=0)
    # put the TF rows into a gene x gene matrix and make it symmetric (the graph is undirected)
    W = np.zeros((n_genes, n_genes))
    W[tf_idx, :] = R
    W = np.maximum(W, W.T)
    A = np.zeros_like(W)
    k = min(k, n_genes - 1)
    # keep the k strongest neighbours of every gene (no self-loop here; it is added below)
    for i in range(n_genes):
        W[i, i] = -1
        nb = np.argsort(-W[i])[:k]
        A[i, nb] = 1
    # symmetric GCN normalisation D^-1/2 (A + I) D^-1/2, so high-degree genes do not dominate the messages
    A = np.maximum(A, A.T) + np.eye(n_genes)
    d = A.sum(1)
    return A / np.sqrt(d[:, None] * d[None, :])


class LinkGNN(nn.Module):
    """logit(i -> j) = f_edge(classical edge scores) + f_node([z_src(i) | z_tgt(j) | z_src(i) * z_tgt(j)]).

    The node pathway ends in a zero-initialised layer, so the *hybrid* model starts out as the classical-prior model
    and the foundation-model embeddings can only add a correction (early stopping on a held-out family decides how
    much of it is kept).  The ablation variants switch pathways off."""

    def __init__(self, d_node: int, d_edge: int, hidden: int = 64, use_graph: bool = True, use_nodes: bool = True,
                 use_edge: bool = True, dropout: float = 0.3, node_dropout: float = 0.5):
        super().__init__()
        self.use_graph, self.use_nodes, self.use_edge = use_graph, use_nodes, use_edge
        if use_nodes:
            # node pathway: input projection, two GCN layers, then separate "as regulator" / "as target" views
            self.inp = nn.Linear(d_node, hidden)
            self.g1 = nn.Linear(hidden, hidden)
            self.g2 = nn.Linear(hidden, hidden)
            self.src = nn.Linear(hidden, hidden)
            self.tgt = nn.Linear(hidden, hidden)
            self.dec_node = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            if use_edge:                                    # start as the prior-only model
                nn.init.zeros_(self.dec_node[-1].weight)
                nn.init.zeros_(self.dec_node[-1].bias)
        # edge pathway: a small MLP on the classical scores of the pair (Pearson, MI, GENIE3, GRNBoost2)
        if use_edge:
            self.dec_edge = nn.Sequential(nn.Linear(d_edge, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(node_dropout)

    def encode(self, x, A):
        # node dropout on the input features makes it harder to memorise single genes from their embedding
        h = F.relu(self.inp(self.drop(x)))
        # each GCN layer averages the neighbours' features; "+ h" is a residual connection that keeps the gene's own
        # features when its neighbourhood is uninformative
        if self.use_graph:
            h = F.relu(A @ self.g1(h)) + h
            h = F.relu(A @ self.g2(self.drop(h))) + h
        # regulation is directed: a gene gets one vector as a regulator (src) and another as a target (tgt)
        return self.src(h), self.tgt(h)

    def forward(self, x, A, e_feat, pairs):
        logit = 0.0
        if self.use_nodes:
            zs, zt = self.encode(x, A)
            # pairs[:, 0] = regulator (TF) index, pairs[:, 1] = target index; a * b captures their interaction
            a, b = zs[pairs[:, 0]], zt[pairs[:, 1]]
            logit = logit + self.dec_node(torch.cat([a, b, a * b], -1)).squeeze(-1)
        # the two pathways are added as logits, so each variant just switches one of them off
        if self.use_edge:
            logit = logit + self.dec_edge(e_feat).squeeze(-1)
        return logit


# Ablation variants: comparing them shows which part (classical priors, embeddings, graph) brings the gain.
VARIANTS = {
    "prior_only": dict(use_nodes=False, use_edge=True, use_graph=False),
    "fm_only": dict(use_nodes=True, use_edge=False, use_graph=False),
    "gnn_graph_only": dict(use_nodes=True, use_edge=False, use_graph=True),
    "hybrid": dict(use_nodes=True, use_edge=True, use_graph=True),
}


def make_graph(node_feats: np.ndarray, A: np.ndarray, edge_feats: np.ndarray, truth: np.ndarray, mask: np.ndarray,
               tf_idx: np.ndarray) -> dict:
    """Tensors of one data set: z-scored node features, adjacency, per-pair edge features, labels."""
    # every scored (TF, gene) pair becomes one training example; ti = TF row, gj = gene column
    ti, gj = np.nonzero(mask)
    # z-score every feature column so that embedding dimensions and expression statistics have the same scale
    x = (node_feats - node_feats.mean(0)) / (node_feats.std(0) + 1e-6)
    return dict(x=torch.as_tensor(x, dtype=torch.float32), A=torch.as_tensor(A, dtype=torch.float32),
                ef=torch.as_tensor(edge_feats[ti, gj], dtype=torch.float32),
                pairs=torch.as_tensor(np.stack([tf_idx[ti], gj], 1), dtype=torch.long),
                y=torch.as_tensor(truth[ti, gj], dtype=torch.float32), ti=ti, gj=gj, shape=truth.shape)


def _graph_loss(model, g):
    logit = model(g["x"], g["A"], g["ef"], g["pairs"])
    # reference edges are rare (a few % of the pairs); pos_weight = negatives / positives balances the two classes
    pos = g["y"].sum().clamp(min=1.0)
    w = (len(g["y"]) - pos) / pos
    return F.binary_cross_entropy_with_logits(logit, g["y"], pos_weight=w)


def graph_to(g: dict, device) -> dict:
    """The tensors of a graph from :func:`make_graph` on ``device`` (index arrays and shape stay as they are)."""
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in g.items()}


def select_pairs(g: dict, keep: np.ndarray) -> dict:
    """Graph ``g`` with only the labelled pairs where ``keep`` is True; nodes, node features and adjacency are
    unchanged (used to split the labelled pairs by gene folds)."""
    idx = np.flatnonzero(keep)
    t = torch.as_tensor(idx, dtype=torch.long, device=g["ef"].device)
    out = dict(g)
    out.update(ef=g["ef"][t], pairs=g["pairs"][t], y=g["y"][t], ti=g["ti"][idx], gj=g["gj"][idx])
    return out


def train_link_model(variant: str, train_graphs: list[dict], val_graph: dict, hidden: int = 64, epochs: int = 150,
                     lr: float = 3e-3, patience: int = 20, seed: int = 0) -> LinkGNN:
    """Full-batch training on ``train_graphs``, early stopping on the loss of ``val_graph``; the model is created on
    the device of the graphs' tensors (see :func:`graph_to`)."""
    torch.manual_seed(seed)
    g0 = train_graphs[0]
    model = LinkGNN(g0["x"].shape[1], g0["ef"].shape[1], hidden, **VARIANTS[variant]).to(g0["x"].device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        # full batch: one step uses every training data set, each with the same weight
        loss = sum(_graph_loss(model, g) for g in train_graphs) / len(train_graphs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = _graph_loss(model, val_graph).item()
        # early stopping: keep the weights with the lowest validation loss, stop after `patience` epochs without gain
        if vl < best - 1e-4:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def predict_matrix(model: LinkGNN, g: dict) -> np.ndarray:
    """Edge probabilities written back into a (TF x gene) matrix, the same format as the other methods' scores."""
    p = torch.sigmoid(model(g["x"], g["A"], g["ef"], g["pairs"])).cpu().numpy()
    # pairs outside the mask (e.g. a TF against itself) are never scored and stay at 0
    S = np.zeros(g["shape"])
    S[g["ti"], g["gj"]] = p
    return S


def leave_family_out(graphs: list[dict], held_out: int, val: int, variants=tuple(VARIANTS), seeds=(0, 1, 2), **kw) -> dict:
    """Train on every graph except ``held_out`` (``val`` is used for early stopping only) and score the held-out
    graph; the score matrix is the mean over ``seeds`` independent initialisations."""
    # neither the held-out family nor the validation family is used for the gradient steps
    train = [g for i, g in enumerate(graphs) if i not in (held_out, val)]
    out = {}
    for v in variants:
        out[v] = np.mean([predict_matrix(train_link_model(v, train, graphs[val], seed=sd, **kw), graphs[held_out]) for sd in seeds], 0)
    return out
