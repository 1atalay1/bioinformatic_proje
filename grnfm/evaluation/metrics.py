"""Evaluation of inferred edge-score matrices against a reference network (BEELINE protocol).

A prediction is a score matrix ``S`` (n_tf x n_genes).  The evaluable pairs are all TF->gene pairs without
self loops (``mask``); a pair is positive if it is an edge of the reference network.  Metrics:

* AUROC           -- area under the ROC curve
* AUPR            -- average precision (area under the precision-recall curve)
* AUPR ratio      -- AUPR divided by the edge density (= AUPR of a random predictor), the BEELINE summary statistic
* EPR             -- early precision ratio: precision of the top-k predictions (k = #true edges) / density
* Precision@k and recall@k for k = #true edges
* AUROC per TF / per target  -- AUROC computed within every TF row (resp. target column) and averaged.  The pooled AUROC
  can be inflated by *node-level* effects (a highly expressed TF or a hub TF gets high scores for every target);
  the within-TF AUROC removes the TF-level effect and asks whether a method ranks the targets of one TF correctly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def edge_metrics(S: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        mask = np.ones_like(truth, dtype=bool)
    s = np.asarray(S, dtype=np.float64)[mask]
    y = np.asarray(truth)[mask].astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return dict(auroc=np.nan, aupr=np.nan, aupr_ratio=np.nan, epr=np.nan, precision_k=np.nan, recall_k=np.nan,
                    auroc_pertf=np.nan, auroc_pertarget=np.nan,
                    n_true=n_pos, n_pairs=len(y), density=n_pos / max(1, len(y)))
    s = np.nan_to_num(s, nan=0.0, posinf=1e12, neginf=-1e12)
    density = n_pos / len(y)
    aupr = average_precision_score(y, s)
    # early precision: break ties pessimistically-neutral by a stable random-free order (ties share their mean)
    order = np.argsort(-s, kind="stable")
    k = n_pos
    top = order[:k]
    # tie-aware precision@k: expected precision under random tie-breaking at the k-th score
    thr = s[order[k - 1]]
    above = s > thr
    n_above, tp_above = int(above.sum()), int(y[above].sum())
    tied = s == thr
    n_tied, tp_tied = int(tied.sum()), int(y[tied].sum())
    exp_tp = tp_above + (k - n_above) * (tp_tied / n_tied)
    prec_k = exp_tp / k
    return dict(auroc=roc_auc_score(y, s), aupr=aupr, aupr_ratio=aupr / density, epr=prec_k / density,
                precision_k=prec_k, recall_k=exp_tp / n_pos, auroc_pertf=_within_auroc(S, truth, mask, axis=1),
                auroc_pertarget=_within_auroc(S, truth, mask, axis=0), n_true=n_pos, n_pairs=len(y), density=density)


def _within_auroc(S, truth, mask, axis):
    """Mean AUROC over the rows (axis=1: one TF at a time) or columns (axis=0: one target) that have both classes."""
    S, truth = np.nan_to_num(np.asarray(S, dtype=np.float64)), np.asarray(truth)
    vals = []
    for i in range(S.shape[0] if axis == 1 else S.shape[1]):
        m = mask[i, :] if axis == 1 else mask[:, i]
        y = truth[i, :][m] if axis == 1 else truth[:, i][m]
        if 0 < y.sum() < len(y):
            vals.append(roc_auc_score(y, (S[i, :] if axis == 1 else S[:, i])[m]))
    return float(np.mean(vals)) if vals else float("nan")


def evaluate_scores(ds, scores: dict[str, np.ndarray], mask: np.ndarray | None = None) -> pd.DataFrame:
    """Evaluate a dict {method: score matrix} on a GRNDataset; returns a tidy DataFrame."""
    truth = ds.truth_matrix()
    m = ds.candidate_mask() if mask is None else mask
    rows = []
    for name, S in scores.items():
        rows.append(dict(dataset=ds.name, family=ds.family, kind=ds.kind, method=name, **edge_metrics(S, truth, m)))
    return pd.DataFrame(rows)


def rank_normalise(S: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Map scores to (0,1] by their rank among evaluable pairs (used to combine scores of different scale)."""
    from scipy.stats import rankdata
    if mask is None:
        mask = np.ones(S.shape, dtype=bool)
    out = np.zeros(S.shape)
    out[mask] = rankdata(S[mask]) / mask.sum()
    return out


def top_edges(S: np.ndarray, genes: list, tfs: list, mask: np.ndarray, k: int = 50) -> pd.DataFrame:
    """Top-k predicted edges as a table (regulator, target, score)."""
    s = np.where(mask, S, -np.inf)
    flat = np.argsort(-s, axis=None)[:k]
    ti, gj = np.unravel_index(flat, s.shape)
    return pd.DataFrame({"regulator": [tfs[i] for i in ti], "target": [genes[j] for j in gj], "score": s[ti, gj]})


def random_baseline_metrics(truth: np.ndarray, mask: np.ndarray, n_draws: int = 20, seed: int = 0) -> dict:
    """Expected metrics of a random predictor (average over ``n_draws`` random score matrices)."""
    rng = np.random.default_rng(seed)
    rows = [edge_metrics(rng.random(truth.shape), truth, mask) for _ in range(n_draws)]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
