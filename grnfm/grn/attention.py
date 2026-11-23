"""GRN inference from the attention weights of a transformer (Emir's part, route 1).

For a regulator TF and a target gene g the evidence for TF -> g is the attention that g's token pays to the
TF's token ("g looks at the genes that explain it").  Attention is averaged over cells, heads and layers.
``extract_*`` return the raw gene x gene attention tensors; :func:`attention_scores` turns them into TF x gene
score matrices for several read-outs (the primary one is registered in ``PRIMARY_ATTENTION``).

scGPT-style read-outs
    full    all expression values visible (as in the official scGPT attention-GRN tutorial)
    masked  the target gene is hidden, the attention of its (query) token over the visible genes is used

Geneformer-style read-out
    attention between the tokens of the rank-ordered cell, accumulated by gene identity (not by position).
"""
from __future__ import annotations

import numpy as np
import torch

from ..models.pretrain import EncodedDataset
from ..models.scgpt_model import MASK_VALUE, ScGPT

PRIMARY_ATTENTION = "q2k_mean"    # target query -> TF key, mean over layers and heads (fixed a priori)


@torch.no_grad()
def extract_scgpt_attention(model: ScGPT, enc: EncodedDataset, mode: str = "full", batch_size: int = 128,
                            max_cells: int | None = None, n_masks: int = 8, mask_ratio: float = 0.4, seed: int = 0):
    """Returns A (layers, heads, G, G) with A[l,h,i,j] = mean attention of query gene i on key gene j."""
    model.eval()
    rng = np.random.default_rng(seed)
    N = enc.n if max_cells is None else min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = enc.ids.shape[1] - 1
    nl, nh = len(model.transformer_encoder.layers), model.transformer_encoder.layers[0].self_attn.nhead
    acc = torch.zeros(nl, nh, G, G, dtype=torch.float64)
    cnt = torch.zeros(G, G, dtype=torch.float64)
    reps = 1 if mode == "full" else n_masks
    for _ in range(reps):
        for s in range(0, N, batch_size):
            idx = rows[s: s + batch_size]
            ids = torch.from_numpy(enc.ids[idx])
            vals = torch.from_numpy(enc.values[idx]).clone()
            B = len(idx)
            if mode == "masked":
                m = torch.rand(B, G) < mask_ratio
                vals[:, 1:][m] = MASK_VALUE
            out = model(ids, vals, return_attn=True)
            att = out["attn"][..., 1:, 1:].double()                   # drop <cls> row/column
            att = att / att.sum(-1, keepdim=True).clamp(min=1e-12)    # renormalise over genes
            if mode == "masked":
                q = m.double()                                        # masked queries only
                k = (~m).double()                                     # attend to visible keys only
                att = att * k[:, None, None, None, :]
                att = att / att.sum(-1, keepdim=True).clamp(min=1e-12)
                w = q[:, None, None, :, None]
                acc += (att * w).sum(0)
                cnt += (q[:, :, None] * k[:, None, :]).sum(0)
            else:
                acc += att.sum(0)
                cnt += B
    if mode == "masked":                  # mean over the cases in which query i was hidden and key j visible
        return (acc / cnt.clamp(min=1)[None, None]).numpy()
    return (acc / cnt[0, 0]).numpy()


@torch.no_grad()
def extract_geneformer_attention(model, enc: EncodedDataset, batch_size: int = 128, max_cells: int | None = None,
                                 seed: int = 0):
    """Returns A (layers, heads, G, G): attention of query gene i on key gene j, averaged over the cells in which
    both genes occur."""
    from ..models.geneformer_model import pad_sequences
    model.eval()
    rng = np.random.default_rng(seed)
    N = enc.n if max_cells is None else min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = len(enc.genes)
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    acc = torch.zeros(nl, nh, G, G, dtype=torch.float64)
    cnt = torch.zeros(G, G, dtype=torch.float64)
    for s in range(0, N, batch_size):
        idx = rows[s: s + batch_size]
        ids, att_mask = pad_sequences([enc.seqs[i] for i in idx])
        pos = [torch.from_numpy(enc.gf_pos[i]) for i in idx]
        out = model(input_ids=ids, attention_mask=att_mask, output_attentions=True)
        att = torch.stack(out.attentions, 1).double()              # (B, layers, heads, L, L)
        for b, p in enumerate(pos):
            L = len(p)
            a = att[b, :, :, :L, :L]
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-12)
            acc[:, :, p[:, None], p[None, :]] += a
            cnt[p[:, None], p[None, :]] += 1
    return (acc / cnt.clamp(min=1)).numpy()


def attention_scores(A: np.ndarray, tf_idx: np.ndarray, layers: str | int = "mean") -> dict[str, np.ndarray]:
    """TF x gene score matrices from an attention tensor A (layers, heads, G, G), entry [l,h,query,key]."""
    Ah = A.mean(1)                                                  # mean over heads: (layers, G, G)
    out = {}
    for name, M in (("mean", Ah.mean(0)), ("last", Ah[-1]), ("first", Ah[0]), ("max", A.max(1).mean(0))):
        out[f"q2k_{name}"] = M[:, tf_idx].T                         # [tf, gene] = attn(query=gene -> key=tf)
        out[f"k2q_{name}"] = M[tf_idx, :]                           # [tf, gene] = attn(query=tf -> key=gene)
        out[f"sym_{name}"] = out[f"q2k_{name}"] + out[f"k2q_{name}"]
    # self-attention of the target onto itself is not an edge
    for k in out:
        out[k] = out[k].copy()
    return out


def oracle_head_score(A, tf_idx, truth, mask):
    """Upper bound used in the analysis only: best single (layer, head) read-out chosen WITH the labels."""
    from ..evaluation.metrics import edge_metrics
    best, best_s = -1, None
    for l in range(A.shape[0]):
        for h in range(A.shape[1]):
            S = A[l, h][:, tf_idx].T
            a = edge_metrics(S, truth, mask)["auroc"]
            if a > best:
                best, best_s = a, S
    return best_s
