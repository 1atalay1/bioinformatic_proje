"""Gene embeddings from the foundation models (node features of the hybrid GNN)."""
from __future__ import annotations

import numpy as np
import torch

from ..models.geneformer_model import pad_sequences
from ..models.pretrain import EncodedDataset


@torch.no_grad()
def scgpt_gene_embeddings(model, enc: EncodedDataset, max_cells: int = 500, batch_size: int = 128, seed: int = 0):
    """Mean contextual embedding (last layer) of every gene over cells -> (G, d_model)."""
    model.eval()
    rows = np.random.default_rng(seed).permutation(enc.n)[:max_cells]
    acc, n = 0.0, 0
    for s in range(0, len(rows), batch_size):
        idx = rows[s: s + batch_size]
        h = model(torch.from_numpy(enc.ids[idx]), torch.from_numpy(enc.values[idx]), return_hidden=True)["hidden"][:, 1:]
        acc = acc + h.sum(0)
        n += len(idx)
    return (acc / n).numpy()


@torch.no_grad()
def geneformer_gene_embeddings(model, enc: EncodedDataset, max_cells: int = 500, batch_size: int = 128, seed: int = 0):
    """Mean contextual embedding (last hidden state) of every gene over the cells in which it is expressed."""
    model.eval()
    rows = np.random.default_rng(seed).permutation(enc.n)[:max_cells]
    G, d = len(enc.genes), model.config.hidden_size
    acc, cnt = torch.zeros(G, d), torch.zeros(G)
    for s in range(0, len(rows), batch_size):
        idx = rows[s: s + batch_size]
        ids, att = pad_sequences([enc.seqs[i] for i in idx])
        h = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[-1]
        for b, i in enumerate(idx):
            p = torch.from_numpy(enc.gf_pos[i])
            acc.index_add_(0, p, h[b, : len(p)])
            cnt.index_add_(0, p, torch.ones(len(p)))
    return (acc / cnt.clamp(min=1)[:, None]).numpy()
