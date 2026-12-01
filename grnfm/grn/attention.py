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
from .device import acc_dtype, model_device, work_dtype

PRIMARY_ATTENTION = "q2k_mean"    # target query -> TF key, mean over layers and heads (fixed a priori)


@torch.no_grad()
def extract_scgpt_attention(model: ScGPT, enc: EncodedDataset, mode: str = "full", batch_size: int = 128,
                            max_cells: int | None = None, n_masks: int = 8, mask_ratio: float = 0.4, seed: int = 0):
    """Returns A (layers, heads, G, G) with A[l,h,i,j] = mean attention of query gene i on key gene j.

    The layers are run one at a time and every attention map is reduced as soon as it is produced, so memory is
    batch x heads x L x L for ONE layer (the 12-layer released model with ~600 genes needs ~0.1 GB per cell instead
    of ~1.4 GB).  Lower ``batch_size`` (e.g. 4-16) for released checkpoints.  Runs on the model's device."""
    model.eval()
    dev = model_device(model)
    wdt, adt = work_dtype(dev), acc_dtype(dev)
    rng = np.random.default_rng(seed)
    N = enc.n if max_cells is None else min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = enc.ids.shape[1] - 1
    layers = model.transformer_encoder.layers
    nl, nh = len(layers), layers[0].self_attn.nhead
    acc = torch.zeros(nl, nh, G, G, dtype=adt, device=dev)
    cnt = torch.zeros(G, G, dtype=adt, device=dev)
    reps = 1 if mode == "full" else n_masks
    for _ in range(reps):
        for s in range(0, N, batch_size):
            idx = rows[s: s + batch_size]
            ids = torch.from_numpy(enc.ids[idx])
            vals = torch.from_numpy(enc.values[idx]).clone()
            B = len(idx)
            if mode == "masked":
                m = torch.rand(B, G) < mask_ratio                     # drawn on the CPU (device-independent)
                vals[:, 1:][m] = MASK_VALUE
                q = m.to(dev).to(wdt)                                 # masked queries only
                k = (~m).to(dev).to(wdt)                              # attend to visible keys only
            ids, vals = ids.to(dev), vals.to(dev)
            pad = ids.eq(model.pad_id)
            x = model.embed(ids, vals)
            for li, layer in enumerate(layers):
                x, att = layer(x, pad, need_weights=True)
                a = att[..., 1:, 1:].to(wdt)                          # drop <cls> row/column: (B, heads, G, G)
                a = a / a.sum(-1, keepdim=True).clamp(min=1e-12)      # renormalise over genes
                if mode == "masked":
                    a = a * k[:, None, None, :]
                    a = a / a.sum(-1, keepdim=True).clamp(min=1e-12)
                    a = a * q[:, None, :, None]
                acc[li] += a.sum(0).to(adt)
                del att, a
            if mode == "masked":
                cnt += (q[:, :, None] * k[:, None, :]).sum(0).to(adt)
            else:
                cnt += B
    acc, cnt = acc.cpu().double(), cnt.cpu().double()
    if mode == "masked":                  # mean over the cases in which query i was hidden and key j visible
        return (acc / cnt.clamp(min=1)[None, None]).numpy()
    return (acc / cnt[0, 0]).numpy()


@torch.no_grad()
def extract_geneformer_attention(model, enc: EncodedDataset, batch_size: int = 128, max_cells: int | None = None,
                                 seed: int = 0):
    """Returns A (layers, heads, G, G): attention of query gene i on key gene j, averaged over the cells in which
    both genes occur.

    ``enc.gf_pos[c]`` gives, for every token of cell c, the index of its gene in the evaluated panel; tokens that are
    context genes outside the panel (-1) or special tokens such as <cls>/<eos> (-2) are dropped and the attention of
    each query is renormalised over the panel genes.  Runs on the model's device; lower ``batch_size`` for 2048-token
    cells (HuggingFace keeps the maps of all layers of a batch at once)."""
    from ..models.geneformer_model import pad_sequences
    model.eval()
    dev = model_device(model)
    wdt, adt = work_dtype(dev), acc_dtype(dev)
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    rng = np.random.default_rng(seed)
    N = enc.n if max_cells is None else min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = len(enc.genes)
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    acc = torch.zeros(nl, nh, G, G, dtype=adt, device=dev)
    cnt = torch.zeros(G, G, dtype=adt, device=dev)
    for s in range(0, N, batch_size):
        idx = rows[s: s + batch_size]
        ids, att_mask = pad_sequences([enc.seqs[i] for i in idx], pad_id)
        out = model(input_ids=ids.to(dev), attention_mask=att_mask.to(dev), output_attentions=True)
        for b, i in enumerate(idx):
            p = torch.as_tensor(np.asarray(enc.gf_pos[i]), dtype=torch.long)
            L = len(p)
            a = torch.stack([o[b, :, :L, :L] for o in out.attentions], 0).to(wdt)   # (layers, heads, L, L)
            keep = p >= 0
            if not bool(keep.all()):
                sel = torch.nonzero(keep).flatten().to(dev)
                a = a.index_select(2, sel).index_select(3, sel)
                p = p[keep]
            p = p.to(dev)
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-12)
            acc[:, :, p[:, None], p[None, :]] += a.to(adt)
            cnt[p[:, None], p[None, :]] += 1
        del out
    return (acc.cpu().double() / cnt.cpu().double().clamp(min=1)).numpy()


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
