"""Corpus encoding and (pre-)training of the scGPT-style and Geneformer-style models.

A *corpus* is a list of :class:`EncodedDataset` objects.  Gene tokens are namespaced by network family
(``"HSC/Gata1"``) so that replicates of the same network share token embeddings -- the same way a real
foundation model shares gene embeddings between studies -- while different networks do not collide.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..data.preprocess import bin_values, gene_medians, rank_value_encode
from .geneformer_model import MASK_ID, PAD_ID, make_mini_geneformer, pad_sequences
from .scgpt_model import MASK_VALUE, ScGPT, masked_mse

CLS_ID = 1               # scGPT <cls>; token id 0 is <pad> in both models
N_SPECIAL_SCGPT = 2      # <pad>, <cls>
N_SPECIAL_GF = 2         # <pad>, <mask>


class Vocab:
    """Gene-token vocabulary shared by every dataset of a corpus."""

    def __init__(self, tokens: list[str]):
        self.tokens = list(dict.fromkeys(tokens))
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)


def build_vocab(datasets) -> tuple[Vocab, Vocab]:
    toks = [f"{d.family}/{g}" for d in datasets for g in d.genes]
    uniq = list(dict.fromkeys(toks))
    scgpt = Vocab(["<pad>", "<cls>"] + uniq)
    gf = Vocab(["<pad>", "<mask>"] + uniq)
    return scgpt, gf


@dataclass
class EncodedDataset:
    name: str
    family: str
    genes: list
    gene_idx_in_vocab: np.ndarray          # (G,) token ids of the genes (same ids for both models' vocabularies)
    # scGPT view
    ids: np.ndarray | None = None          # (N, G+1)  <cls> + gene tokens
    values: np.ndarray | None = None       # (N, G+1)  binned expression (0 for <cls>)
    # Geneformer view
    seqs: list | None = None               # list of token-id arrays in rank order
    gf_pos: list | None = None             # list of gene-index arrays in rank order (index into dataset genes)
    train_idx: np.ndarray | None = None    # cells used for the self-supervised loss
    val_idx: np.ndarray | None = None      # held-out cells for early stopping (no labels involved)

    @property
    def n(self):
        return len(self.values) if self.values is not None else len(self.seqs)


def encode_dataset(ds, vocab_sc: Vocab, vocab_gf: Vocab, n_bins: int = 51, bin_mode: str = "global",
                   max_len: int | None = None) -> EncodedDataset:
    logX = ds.logX
    G = ds.n_genes
    tok_sc = np.array([vocab_sc.index[f"{ds.family}/{g}"] for g in ds.genes])
    tok_gf = np.array([vocab_gf.index[f"{ds.family}/{g}"] for g in ds.genes])
    assert (tok_sc == tok_gf).all()
    vals, _ = bin_values(logX, n_bins=n_bins, mode=bin_mode)
    ids = np.concatenate([np.full((ds.n_cells, 1), CLS_ID), np.tile(tok_sc, (ds.n_cells, 1))], 1).astype(np.int64)
    values = np.concatenate([np.zeros((ds.n_cells, 1), np.float32), vals], 1)
    med = gene_medians(ds.X)
    pos = rank_value_encode(ds.X, med, max_len=max_len)
    seqs = [tok_gf[p] for p in pos]
    keep = np.array([len(p) > 0 for p in pos])           # cells without any expressed gene carry no information
    if not keep.all():
        ids, values = ids[keep], values[keep]
        seqs, pos = [x for x, k in zip(seqs, keep) if k], [x for x, k in zip(pos, keep) if k]
    enc = EncodedDataset(ds.name, ds.family, ds.genes, tok_sc, ids, values, seqs, pos)
    return split_validation(enc, 0.1)


def pretraining_rows(n_cells: int, cap: int | None = None, val_frac: float = 0.1, seed: int = 0) -> np.ndarray:
    """Indices of the cells of a data set that enter the pre-training corpus (same rule as ``split_validation`` + cap)."""
    perm = np.random.default_rng(seed).permutation(n_cells)
    nv = int(round(val_frac * n_cells)) if n_cells >= 50 else 0
    rows = np.sort(perm[nv:])
    return rows[:cap] if cap else rows


def split_validation(enc: EncodedDataset, frac: float = 0.1, seed: int = 0) -> EncodedDataset:
    perm = np.random.default_rng(seed).permutation(enc.n)
    nv = int(round(frac * enc.n)) if enc.n >= 50 else 0
    enc.val_idx, enc.train_idx = np.sort(perm[:nv]), np.sort(perm[nv:])
    return enc


# ----------------------------------------------------------------------------------- models
def new_scgpt(vocab: Vocab, d_model=64, nlayers=2, nhead=4, d_hid=128, dropout=0.1, n_bins=51, seed=0) -> ScGPT:
    torch.manual_seed(seed)
    return ScGPT(len(vocab), d_model=d_model, nhead=nhead, d_hid=d_hid, nlayers=nlayers, dropout=dropout, pad_id=0,
                 n_bins=n_bins)


def new_geneformer(vocab: Vocab, d_model=64, nlayers=2, nhead=4, d_hid=128, dropout=0.1, max_len=512, seed=0):
    torch.manual_seed(seed)
    return make_mini_geneformer(len(vocab), d_model, nlayers, nhead, d_hid, max_len, dropout)


# ----------------------------------------------------------------------------------- batching
def _batches(corpus, batch_size: int, rng: np.random.Generator):
    out = []
    for k, e in enumerate(corpus):
        rows = e.train_idx if e.train_idx is not None else np.arange(e.n)
        perm = rng.permutation(rows)
        out += [(k, perm[i: i + batch_size]) for i in range(0, len(perm), batch_size)]
    rng.shuffle(out)
    return out


def _n_train(corpus):
    return [len(e.train_idx) if e.train_idx is not None else e.n for e in corpus]


class _EarlyStopper:
    def __init__(self, patience):
        self.patience, self.best, self.bad, self.state = patience, float("inf"), 0, None

    def update(self, val, model) -> bool:
        if val < self.best - 1e-5:
            self.best, self.bad = val, 0
            self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            self.bad += 1
        return self.bad >= self.patience

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)


def _lr_at(step, total, base, warm=50):
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) * 0.95 + 0.05 * base


# ------------------------------------------------------------------------------ scGPT training
def _scgpt_batch_loss(model, e, idx, rng, mask_range, nb, fixed=False):
    ids = torch.from_numpy(e.ids[idx])
    vals = torch.from_numpy(e.values[idx])
    B, L = vals.shape
    ratio = torch.from_numpy(rng.uniform(*mask_range, size=(B, 1))).float()
    m = torch.from_numpy(rng.random((B, L - 1))) < ratio
    m[np.arange(B), rng.integers(0, L - 1, B)] = True
    inp = vals.clone()
    inp[:, 1:][m] = MASK_VALUE
    pred = model(ids, inp)["pred"]
    return masked_mse(pred[:, 1:], vals[:, 1:] / nb, m)


@torch.no_grad()
def _scgpt_val(model, corpus, mask_range, nb, batch_size=256):
    model.eval()
    rng = np.random.default_rng(12345)                       # fixed masks -> comparable across epochs
    tot, n = 0.0, 0
    for e in corpus:
        if e.val_idx is None or len(e.val_idx) == 0:
            continue
        for i in range(0, len(e.val_idx), batch_size):
            idx = e.val_idx[i: i + batch_size]
            tot += _scgpt_batch_loss(model, e, idx, rng, mask_range, nb).item() * len(idx)
            n += len(idx)
    model.train()
    return tot / n if n else float("nan")


def _effective_epochs(epochs, min_steps, corpus, batch_size):
    spe = max(1, sum(math.ceil(n / batch_size) for n in _n_train(corpus)))
    return max(epochs, math.ceil(min_steps / spe)) if min_steps else epochs


def train_scgpt(model: ScGPT, corpus: list[EncodedDataset], epochs: int = 60, lr: float = 2e-3, batch_size: int = 128,
                mask_range=(0.15, 0.6), seed: int = 0, patience: int = 8, log_every: int = 0, tag: str = "",
                min_steps: int = 0):
    """Masked value prediction: hide a random fraction of the genes of each cell, predict their binned values.
    Early stopping on the masked-value loss of held-out cells (self-supervised; the reference network is never used)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    epochs = _effective_epochs(epochs, min_steps, corpus, batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * sum(math.ceil(n / batch_size) for n in _n_train(corpus))
    step, t0, hist, stop = 0, time.time(), [], _EarlyStopper(patience)
    nb = model.n_bins - 1
    model.train()
    for ep in range(epochs):
        run, cnt = 0.0, 0
        for k, idx in _batches(corpus, batch_size, rng):
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, lr)
            loss = _scgpt_batch_loss(model, corpus[k], idx, rng, mask_range, nb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
            cnt += 1
            step += 1
        val = _scgpt_val(model, corpus, mask_range, nb)
        hist.append((run / max(cnt, 1), val))
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  [scGPT {tag}] epoch {ep + 1}/{epochs} train {hist[-1][0]:.4f} val {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if not math.isnan(val) and stop.update(val, model):
            break
    stop.restore(model)
    model.eval()
    return hist


# --------------------------------------------------------------------------- Geneformer training
def mlm_mask_batch(ids: torch.Tensor, rng: np.random.Generator, vocab_size: int, n_special: int = N_SPECIAL_GF,
                   min_masked: int = 1):
    """BERT masking (80% <mask>, 10% random token, 10% unchanged).  Ratio adapts to the sequence length:
    short gene panels need a larger ratio than the 15% used for 2048-token cells, otherwise the masked token
    is trivially recovered by elimination (every cell contains the same genes)."""
    B, L = ids.shape
    valid = ids != PAD_ID
    lens = valid.sum(1)
    ratio = np.clip(4.0 / np.maximum(lens.numpy(), 1), 0.15, 0.5)
    sel = (torch.from_numpy(rng.random((B, L))) < torch.from_numpy(ratio).float()[:, None]) & valid
    for b in np.flatnonzero(sel.sum(1).numpy() < min_masked):
        cand = torch.nonzero(valid[b]).flatten()
        sel[b, cand[torch.from_numpy(rng.integers(0, len(cand), min_masked))]] = True
    labels = torch.where(sel, ids, torch.full_like(ids, -100))
    r = torch.from_numpy(rng.random((B, L)))
    inp = ids.clone()
    inp[sel & (r < 0.8)] = MASK_ID
    rnd = sel & (r >= 0.8) & (r < 0.9)
    inp[rnd] = torch.from_numpy(rng.integers(n_special, vocab_size, int(rnd.sum())))
    return inp, labels


def _gf_batch_loss(model, e, idx, rng, vocab_size, token_dropout):
    seqs = []
    for i in idx:
        s = e.seqs[i]
        if token_dropout and len(s) > 4:
            keep = rng.random(len(s)) >= rng.uniform(*token_dropout)
            keep[rng.integers(len(s))] = True
            s = s[keep]
        seqs.append(s)
    ids, att = pad_sequences(seqs)
    inp, labels = mlm_mask_batch(ids, rng, vocab_size)
    return model(input_ids=inp, attention_mask=att, labels=labels).loss


@torch.no_grad()
def _gf_val(model, corpus, vocab_size, batch_size=256):
    model.eval()
    rng = np.random.default_rng(12345)
    tot, n = 0.0, 0
    for e in corpus:
        if e.val_idx is None or len(e.val_idx) == 0:
            continue
        for i in range(0, len(e.val_idx), batch_size):
            idx = e.val_idx[i: i + batch_size]
            tot += _gf_batch_loss(model, e, idx, rng, vocab_size, None).item() * len(idx)
            n += len(idx)
    model.train()
    return tot / n if n else float("nan")


def train_geneformer(model, corpus: list[EncodedDataset], vocab_size: int, epochs: int = 60, lr: float = 1e-3,
                     batch_size: int = 128, seed: int = 0, token_dropout=(0.0, 0.3), patience: int = 8,
                     log_every: int = 0, tag: str = "", min_steps: int = 0):
    """Masked-token prediction on rank-value encoded cells (random gene omission as augmentation)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    epochs = _effective_epochs(epochs, min_steps, corpus, batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * sum(math.ceil(n / batch_size) for n in _n_train(corpus))
    step, t0, hist, stop = 0, time.time(), [], _EarlyStopper(patience)
    model.train()
    for ep in range(epochs):
        run, cnt = 0.0, 0
        for k, idx in _batches(corpus, batch_size, rng):
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, lr)
            loss = _gf_batch_loss(model, corpus[k], idx, rng, vocab_size, token_dropout)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
            cnt += 1
            step += 1
        val = _gf_val(model, corpus, vocab_size)
        hist.append((run / max(cnt, 1), val))
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  [Geneformer {tag}] epoch {ep + 1}/{epochs} train {hist[-1][0]:.4f} val {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if not math.isnan(val) and stop.update(val, model):
            break
    stop.restore(model)
    model.eval()
    return hist
