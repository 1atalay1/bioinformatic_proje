"""GRN inference by in silico perturbation (Emir's part, route 2).

A transcription factor is computationally "switched off" and the change the model predicts for every other
gene is measured; a large change of gene g when TF is silenced is evidence for the edge TF -> g.

* scGPT-style    : the TF's expression value is set to 0 (bin 0).  The model has no explicit "all genes ->
                   all genes" output, therefore the effect is read out on genes whose own value is hidden
                   (the model must infer them from the visible genes, including the TF):
                   score[TF, g] = mean over cells and random masks of | pred_KO(g) - pred_WT(g) |
                   (the signed mean is returned as well).
* Geneformer-style: in silico *deletion* of the TF token from the rank-value encoded cell (Geneformer's
                   ``InSilicoPerturber``); score[TF, g] = mean over cells of 1 - cos(emb_WT(g), emb_KO(g)) of the
                   contextual gene embeddings.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models.geneformer_model import pad_sequences
from ..models.pretrain import EncodedDataset
from ..models.scgpt_model import MASK_VALUE, ScGPT


@torch.no_grad()
def scgpt_perturbation(model: ScGPT, enc: EncodedDataset, tf_idx: np.ndarray, max_cells: int = 500, n_masks: int = 8,
                       mask_ratio: float = 0.4, batch_size: int = 256, seed: int = 0, ko_value: float = 0.0):
    model.eval()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    N = min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = enc.ids.shape[1] - 1
    T = len(tf_idx)
    s_abs = torch.zeros(T, G, dtype=torch.float64)
    s_sgn = torch.zeros(T, G, dtype=torch.float64)
    cnt = torch.zeros(T, G, dtype=torch.float64)
    tf_t = torch.as_tensor(tf_idx)
    for _ in range(n_masks):
        for s in range(0, N, batch_size):
            idx = rows[s: s + batch_size]
            ids = torch.from_numpy(enc.ids[idx])
            vals = torch.from_numpy(enc.values[idx]).clone()
            B = len(idx)
            m = torch.rand(B, G) < mask_ratio
            m[torch.arange(B), torch.randint(0, G, (B,))] = True
            vals[:, 1:][m] = MASK_VALUE
            wt = model(ids, vals)["pred"][:, 1:]
            for a in range(T):
                t = int(tf_t[a])
                vis = ~m[:, t]                                   # the TF must be visible to be switched off
                if not vis.any():
                    continue
                v2 = vals[vis].clone()
                v2[:, 1 + t] = ko_value
                ko = model(ids[vis], v2)["pred"][:, 1:]
                d = (ko - wt[vis]).double()
                w = m[vis].double()
                w[:, t] = 0
                s_abs[a] += (d.abs() * w).sum(0)
                s_sgn[a] += (d * w).sum(0)
                cnt[a] += w.sum(0)
    cnt = cnt.clamp(min=1)
    return (s_abs / cnt).numpy(), (s_sgn / cnt).numpy()


@torch.no_grad()
def geneformer_perturbation(model, enc: EncodedDataset, tf_idx: np.ndarray, max_cells: int = 500,
                            batch_size: int = 128, seed: int = 0, layer: int = -1):
    """In silico deletion.  ``layer`` selects the hidden state (-1 = last layer; Geneformer's default for released
    models is the second-to-last, pass -2)."""
    model.eval()
    rng = np.random.default_rng(seed)
    N = min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = len(enc.genes)
    T = len(tf_idx)
    S = torch.zeros(T, G, dtype=torch.float64)
    C = torch.zeros(T, G, dtype=torch.float64)
    for s in range(0, N, batch_size):
        idx = rows[s: s + batch_size]
        seqs = [enc.seqs[i] for i in idx]
        pos = [torch.from_numpy(enc.gf_pos[i]) for i in idx]                  # gene index per token position
        ids, att = pad_sequences(seqs)
        lens = att.sum(1)
        hid = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[layer]
        gpos = torch.full(ids.shape, -1, dtype=torch.long)
        for b, p in enumerate(pos):
            gpos[b, : len(p)] = p
        for a, t in enumerate(tf_idx):
            has = (gpos == int(t)).any(1)
            if not has.any():
                continue
            b_idx = torch.nonzero(has).flatten()
            tpos = (gpos[b_idx] == int(t)).float().argmax(1)                # position of the TF token
            L = ids.shape[1]
            ar = torch.arange(L - 1)[None, :]
            src = ar + (ar >= tpos[:, None]).long()                         # skip the deleted position
            new_ids = ids[b_idx].gather(1, src)
            new_len = lens[b_idx] - 1
            valid = ar < new_len[:, None]
            new_ids = torch.where(valid, new_ids, torch.zeros_like(new_ids))
            new_gpos = gpos[b_idx].gather(1, src)
            h_ko = model(input_ids=new_ids, attention_mask=valid.long(), output_hidden_states=True).hidden_states[layer]
            h_wt = hid[b_idx].gather(1, src[:, :, None].expand(-1, -1, hid.shape[-1]))
            shift = 1.0 - F.cosine_similarity(h_ko, h_wt, dim=-1)           # (b, L-1)
            ok = valid & (new_gpos >= 0)
            g = new_gpos[ok]
            S[a].index_add_(0, g, shift[ok].double())
            C[a].index_add_(0, g, torch.ones_like(g, dtype=torch.float64))
    return (S / C.clamp(min=1)).numpy()
