"""Gene embeddings from the foundation models (node features of the hybrid GNN).  Run on the model's device."""
from __future__ import annotations

import numpy as np
import torch

from ..models.geneformer_model import pad_sequences
from ..models.pretrain import EncodedDataset
from .device import model_device


@torch.no_grad()
def scgpt_gene_embeddings(model, enc: EncodedDataset, max_cells: int = 500, batch_size: int = 128, seed: int = 0):
    """Mean contextual embedding (last layer) of every gene over cells -> (G, d_model)."""
    model.eval()
    dev = model_device(model)
    rows = np.random.default_rng(seed).permutation(enc.n)[:max_cells]
    acc, n = 0.0, 0
    for s in range(0, len(rows), batch_size):
        idx = rows[s: s + batch_size]
        h = model(torch.from_numpy(enc.ids[idx]).to(dev), torch.from_numpy(enc.values[idx]).to(dev),
                  return_hidden=True)["hidden"][:, 1:]
        acc = acc + h.sum(0)
        n += len(idx)
    return (acc / n).cpu().numpy()


@torch.no_grad()
def geneformer_gene_embeddings(model, enc: EncodedDataset, max_cells: int = 500, batch_size: int = 128, seed: int = 0,
                               layer: int = -1):
    """Mean contextual embedding of every panel gene over the cells in which it is expressed.  ``layer`` = hidden
    state used (-1 last; Geneformer's own embedding extractor uses -2 for released models).  Context genes outside
    the panel and special tokens (negative ``gf_pos``) are skipped."""
    model.eval()
    dev = model_device(model)
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    rows = np.random.default_rng(seed).permutation(enc.n)[:max_cells]
    G, d = len(enc.genes), model.config.hidden_size
    acc, cnt = torch.zeros(G, d, device=dev), torch.zeros(G, device=dev)
    for s in range(0, len(rows), batch_size):
        idx = rows[s: s + batch_size]
        ids, att = pad_sequences([enc.seqs[i] for i in idx], pad_id)
        h = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True).hidden_states[layer]
        for b, i in enumerate(idx):
            p = torch.as_tensor(np.asarray(enc.gf_pos[i]), dtype=torch.long).to(dev)
            hb = h[b, : len(p)]
            keep = p >= 0
            if not bool(keep.all()):
                p, hb = p[keep], hb[keep]
            acc.index_add_(0, p, hb)
            cnt.index_add_(0, p, torch.ones(len(p), device=dev))
    return (acc / cnt.clamp(min=1)[:, None]).cpu().numpy()
