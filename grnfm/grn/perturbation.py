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

Position-shift null correction (Geneformer)
    Deleting a token moves every lower-ranked token one position to the left.  BERT uses absolute position
    embeddings, so this shift alone changes the embeddings of all downstream genes - an untrained model then scores
    *below* chance (AUROC 0.44 in results/RESULTS.txt).  ``null="position_matched"`` therefore also deletes a
    control token next to the TF (the next lower-ranked token, else the next higher-ranked one) and scores
        shift(g | TF deleted) - shift(g | control deleted).
    Every gene ranked below both deleted tokens is moved by exactly one position in both deletions, so the positional
    artefact cancels; what remains is the effect of removing the TF instead of a gene of almost the same rank.

All functions run on the model's device (inputs are moved there; random masks are drawn on the CPU).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models.geneformer_model import SPECIAL_POS, pad_sequences
from ..models.pretrain import EncodedDataset
from ..models.scgpt_model import MASK_VALUE, ScGPT
from .device import acc_dtype, model_device


def _rows(T: int, tf_rows) -> list[int]:
    return list(range(T)) if tf_rows is None else [int(a) for a in tf_rows]


@torch.no_grad()
def scgpt_perturbation(model: ScGPT, enc: EncodedDataset, tf_idx: np.ndarray, max_cells: int = 500, n_masks: int = 8,
                       mask_ratio: float = 0.4, batch_size: int = 256, seed: int = 0, ko_value: float = 0.0,
                       tf_rows=None):
    """Returns (mean |change|, mean signed change), each (n_tf, G).  ``tf_rows`` (positions into ``tf_idx``) limits
    the knock-outs to the regulators that are evaluated; the other rows stay 0."""
    model.eval()
    dev = model_device(model)
    adt = acc_dtype(dev)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    N = min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = enc.ids.shape[1] - 1
    T = len(tf_idx)
    s_abs = torch.zeros(T, G, dtype=adt, device=dev)
    s_sgn = torch.zeros(T, G, dtype=adt, device=dev)
    cnt = torch.zeros(T, G, dtype=adt, device=dev)
    tf_t = torch.as_tensor(tf_idx)
    todo = _rows(T, tf_rows)
    for _ in range(n_masks):
        for s in range(0, N, batch_size):
            idx = rows[s: s + batch_size]
            ids = torch.from_numpy(enc.ids[idx])
            vals = torch.from_numpy(enc.values[idx]).clone()
            B = len(idx)
            m = torch.rand(B, G) < mask_ratio                    # CPU random stream (device-independent)
            m[torch.arange(B), torch.randint(0, G, (B,))] = True
            vals[:, 1:][m] = MASK_VALUE
            ids, vals, m = ids.to(dev), vals.to(dev), m.to(dev)
            wt = model(ids, vals)["pred"][:, 1:]
            for a in todo:
                t = int(tf_t[a])
                vis = ~m[:, t]                                   # the TF must be visible to be switched off
                if not vis.any():
                    continue
                v2 = vals[vis].clone()
                v2[:, 1 + t] = ko_value
                ko = model(ids[vis], v2)["pred"][:, 1:]
                d = (ko - wt[vis]).to(adt)
                w = m[vis].to(adt)
                w[:, t] = 0
                s_abs[a] += (d.abs() * w).sum(0)
                s_sgn[a] += (d * w).sum(0)
                cnt[a] += w.sum(0)
    cnt = cnt.clamp(min=1)
    return (s_abs / cnt).cpu().double().numpy(), (s_sgn / cnt).cpu().double().numpy()


def _delete_and_shift(model, ids, lens, del_pos, h_wt, layer, pad_id):
    """Delete token ``del_pos[b]`` of every row b and return (1 - cos shift in the NEW frame (b, L-1), src, valid):
    new position i holds old position ``src[b, i]``; ``valid`` marks real (non-padding) new positions."""
    L = ids.shape[1]
    ar = torch.arange(L - 1, device=ids.device)[None, :]
    src = ar + (ar >= del_pos[:, None]).long()                      # skip the deleted position
    new_ids = ids.gather(1, src)
    valid = ar < (lens - 1)[:, None]
    new_ids = torch.where(valid, new_ids, torch.full_like(new_ids, pad_id))
    h_ko = model(input_ids=new_ids, attention_mask=valid.long(), output_hidden_states=True).hidden_states[layer]
    h_al = h_wt.gather(1, src[:, :, None].expand(-1, -1, h_wt.shape[-1]))
    return 1.0 - F.cosine_similarity(h_ko, h_al, dim=-1), src, valid


@torch.no_grad()
def geneformer_perturbation(model, enc: EncodedDataset, tf_idx: np.ndarray, max_cells: int = 500,
                            batch_size: int = 128, seed: int = 0, layer: int = -1, null: str = "none", tf_rows=None):
    """In silico deletion.  ``layer`` selects the hidden state (-1 = last layer; Geneformer's default for released
    models is the second-to-last, pass -2).  ``null``: ``"none"`` (raw shift, as used for the mini models) or
    ``"position_matched"`` (see module docstring).  ``tf_rows`` limits the deletions to some regulators."""
    if null not in ("none", "position_matched"):
        raise ValueError(null)
    model.eval()
    dev = model_device(model)
    adt = acc_dtype(dev)
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    rng = np.random.default_rng(seed)
    N = min(enc.n, max_cells)
    rows = rng.permutation(enc.n)[:N]
    G = len(enc.genes)
    T = len(tf_idx)
    todo = _rows(T, tf_rows)
    S = torch.zeros(T, G, dtype=adt, device=dev)
    C = torch.zeros(T, G, dtype=adt, device=dev)
    for s in range(0, N, batch_size):
        idx = rows[s: s + batch_size]
        seqs = [enc.seqs[i] for i in idx]
        pos = [torch.as_tensor(np.asarray(enc.gf_pos[i]), dtype=torch.long) for i in idx]   # panel gene per token
        ids, att = pad_sequences(seqs, pad_id)
        ids, att = ids.to(dev), att.to(dev)
        lens = att.sum(1)
        hid = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[layer]
        gpos = torch.full(ids.shape, -1, dtype=torch.long)
        for b, p in enumerate(pos):
            gpos[b, : len(p)] = p
        gpos = gpos.to(dev)
        L = ids.shape[1]
        for a in todo:
            t = int(tf_idx[a])
            has = (gpos == t).any(1)
            if not has.any():
                continue
            b_idx = torch.nonzero(has).flatten()
            gb, lb = gpos[b_idx], lens[b_idx]
            tpos = (gb == t).float().argmax(1)                              # position of the TF token
            shift, src, valid = _delete_and_shift(model, ids[b_idx], lb, tpos, hid[b_idx], layer, pad_id)
            if null == "none":
                new_gpos = gb.gather(1, src)
                ok = valid & (new_gpos >= 0)
                g = new_gpos[ok]
                S[a].index_add_(0, g, shift[ok].to(adt))
                C[a].index_add_(0, g, torch.ones_like(g, dtype=adt))
                continue
            # ---- position-matched control deletion: neighbouring non-special token
            nxt, prv = tpos + 1, tpos - 1
            nxt_ok = (nxt < lb) & (gb.gather(1, nxt.clamp(max=L - 1)[:, None]).squeeze(1) != SPECIAL_POS)
            prv_ok = (prv >= 0) & (gb.gather(1, prv.clamp(min=0)[:, None]).squeeze(1) != SPECIAL_POS)
            use = nxt_ok | prv_ok
            if not use.any():
                continue
            u = torch.nonzero(use).flatten()
            cpos = torch.where(nxt_ok, nxt, prv)[u]
            shift_c, src_c, valid_c = _delete_and_shift(model, ids[b_idx][u], lb[u], cpos, hid[b_idx][u], layer, pad_id)
            old_t = torch.zeros(len(u), L, dtype=shift.dtype, device=dev)
            old_c = torch.zeros_like(old_t)
            old_t.scatter_(1, src[u], torch.where(valid[u], shift[u], torch.zeros_like(shift[u])))
            old_c.scatter_(1, src_c, torch.where(valid_c, shift_c, torch.zeros_like(shift_c)))
            ar = torch.arange(L, device=dev)[None, :]
            gu = gb[u]
            ok = (ar < lb[u][:, None]) & (ar != tpos[u][:, None]) & (ar != cpos[:, None]) & (gu >= 0)
            g = gu[ok]
            S[a].index_add_(0, g, (old_t - old_c)[ok].to(adt))
            C[a].index_add_(0, g, torch.ones_like(g, dtype=adt))
    return (S / C.clamp(min=1)).cpu().double().numpy()
