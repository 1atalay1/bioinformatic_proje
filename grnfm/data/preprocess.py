"""Pre-processing and model-specific input encodings.

* ``normalize_expression``     -- log1p / CPM + log1p (used by the classical methods and the models)
* ``bin_values``               -- scGPT value binning (per-cell, as in the paper, or global for tiny gene panels)
* ``rank_value_encode``        -- Geneformer rank-value encoding (median-normalised, descending rank)
"""
from __future__ import annotations

import numpy as np


def normalize_expression(X: np.ndarray, mode: str = "log1p") -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if mode == "log1p":
        return np.log1p(X)
    if mode == "cpm_log1p":
        tot = X.sum(1, keepdims=True)
        tot[tot == 0] = 1.0
        return np.log1p(X / tot * np.median(tot))
    if mode == "none":
        return X
    raise ValueError(mode)


def to_linear(X: np.ndarray, scale: str) -> np.ndarray:
    """Undo a log(x + 1) transform (``scale`` = log2 | ln | log10); counts / linear values are returned unchanged.

    Geneformer's rank-value encoding divides by the cell's total and by corpus medians, which is only meaningful on a
    linear scale.  Negative values (e.g. scaled data) are set to 0 = not expressed."""
    X = np.asarray(X, dtype=np.float64)
    if scale in ("counts", "linear"):
        out = X
    elif scale == "log2":
        out = np.exp2(X) - 1.0
    elif scale == "ln":
        out = np.expm1(X)
    elif scale == "log10":
        out = np.power(10.0, X) - 1.0
    else:
        raise ValueError(scale)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, None)


# ------------------------------------------------------------------------------ scGPT
def bin_values(logX: np.ndarray, n_bins: int = 51, mode: str = "global", edges: np.ndarray | None = None):
    """Discretise expression into ``n_bins`` integer bins (0 = not expressed, 1..n_bins-1 quantile bins).

    mode "cell"  : scGPT's original recipe -- quantile bins computed *per cell* over its non-zero genes.
    mode "global": quantile bins computed once over all non-zero values of the data set.  With only
                   7-400 genes per cell a per-cell binning would erase absolute expression levels, so this is
                   the default for the small simulated panels (documented deviation).
    Returns (binned float array, edges or None).
    """
    X = np.asarray(logX)
    out = np.zeros(X.shape, dtype=np.float32)
    if mode == "cell":
        for i in range(X.shape[0]):
            nz = X[i] > 0
            if nz.sum() == 0:
                continue
            e = np.quantile(X[i, nz], np.linspace(0, 1, n_bins)[1:-1]) if nz.sum() > 1 else np.array([])
            out[i, nz] = np.digitize(X[i, nz], e) + 1
        return out, None
    if edges is None:
        nz = X[X > 0]
        edges = np.unique(np.quantile(nz, np.linspace(0, 1, n_bins)[1:-1])) if nz.size else np.array([])
    out = np.where(X > 0, np.digitize(X, edges) + 1, 0).astype(np.float32)
    return out, edges


# ------------------------------------------------------------------------------ Geneformer
def gene_medians(X: np.ndarray) -> np.ndarray:
    """Per-gene median of *non-zero* normalised expression (Geneformer's gene-median dictionary)."""
    X = np.asarray(X, dtype=np.float64)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    norm = X / tot * 1e4
    med = np.ones(X.shape[1])
    for j in range(X.shape[1]):
        nz = norm[:, j][norm[:, j] > 0]
        if nz.size:
            med[j] = np.median(nz)
    return med


def rank_value_encode(X: np.ndarray, medians: np.ndarray, max_len: int | None = None) -> list[np.ndarray]:
    """Geneformer 'rank value encoding'.

    Counts are scaled to 10,000 per cell, divided by the gene's median in the (pre-training) corpus, and genes are
    sorted by decreasing normalised value.  Returns, for each cell, the gene *indices* (0..G-1) in rank order;
    only expressed genes are kept and the sequence is truncated at ``max_len``."""
    X = np.asarray(X, dtype=np.float64)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    norm = X / tot * 1e4 / medians[None, :]
    seqs = []
    for i in range(X.shape[0]):
        nz = np.flatnonzero(X[i] > 0)
        order = nz[np.argsort(-norm[i, nz], kind="stable")]
        seqs.append(order[:max_len] if max_len else order)
    return seqs
