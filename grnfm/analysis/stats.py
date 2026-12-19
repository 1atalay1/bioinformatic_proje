"""Statistical comparison of GRN-inference methods across data sets (Bilge's part).

Layout: a *score matrix* M (data sets x methods) of one metric (higher = better).

* average ranks per method (rank 1 = best on a data set; ties share the mean rank)
* Friedman test (omnibus) + Nemenyi critical difference (Demsar 2006)
* pairwise Wilcoxon signed-rank tests with Holm correction (+ matched-pairs effect size r and win/tie/loss)
* one-sided Wilcoxon test of every method against the random baseline
* cluster bootstrap confidence intervals of the mean metric (resampling data sets)

Why data sets and not runs: the 22 real runs come from only 7 data sets, and the runs of one data set share cells
and scores.  Treating them as 22 independent samples would make the p-values too small (pseudo-replication), so the
tests use one value per data set.  With n = 7, a two-sided Wilcoxon test can reach at best p = 2 / 2^7 = 0.016
(7 wins out of 7).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def score_matrix(df: pd.DataFrame, metric: str = "aupr_ratio", methods: list[str] | None = None,
                 datasets: list[str] | None = None) -> pd.DataFrame:
    """Pivot tidy metric table to data sets x methods; keeps only complete rows."""
    # several runs of one data set are averaged into one row (aggfunc="mean")
    d = df[df.get("primary", True) == True] if "primary" in df.columns else df   # noqa: E712
    M = d.pivot_table(index="dataset", columns="method", values=metric, aggfunc="mean")
    if methods:
        M = M[[m for m in methods if m in M.columns]]
    if datasets:
        M = M.loc[[x for x in datasets if x in M.index]]
    # a data set missing any method is dropped, so every method is compared on the same rows
    return M.dropna(axis=0, how="any")


def average_ranks(M: pd.DataFrame) -> pd.Series:
    """Mean rank of every method over the data sets (lower = better), the input of the Friedman/Nemenyi test."""
    R = M.rank(axis=1, ascending=False, method="average")
    return R.mean(axis=0).sort_values()


def friedman(M: pd.DataFrame) -> dict:
    """Omnibus test: do the methods' ranks differ at all across data sets?  Only then are pairwise tests read."""
    if M.shape[1] < 3 or M.shape[0] < 3:
        return dict(statistic=np.nan, p=np.nan, n=M.shape[0], k=M.shape[1])
    s, p = stats.friedmanchisquare(*[M[c].to_numpy() for c in M.columns])
    n, k = M.shape
    # Iman-Davenport F correction (less conservative)
    f = (n - 1) * s / (n * (k - 1) - s) if n * (k - 1) - s > 0 else np.inf
    p_f = stats.f.sf(f, k - 1, (k - 1) * (n - 1))
    return dict(statistic=s, p=p, iman_davenport_F=f, p_iman_davenport=p_f, n=n, k=k)


def nemenyi_cd(n_datasets: int, k_methods: int, alpha: float = 0.05) -> float:
    """Critical difference: two methods whose average ranks differ by more than this differ significantly."""
    q = stats.studentized_range.ppf(1 - alpha, k_methods, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k_methods * (k_methods + 1) / (6.0 * n_datasets)))


def pairwise_wilcoxon(M: pd.DataFrame, reference: str | None = None, alpha: float = 0.05) -> pd.DataFrame:
    """Two-sided Wilcoxon signed-rank tests with Holm correction (all pairs, or each method vs ``reference``)."""
    pairs = [(reference, m) for m in M.columns if m != reference] if reference else list(itertools.combinations(M.columns, 2))
    rows = []
    for a, b in pairs:
        d = M[a] - M[b]
        d = d[d != 0]
        # with fewer than 6 non-zero differences the test cannot reach p < 0.05, so no p-value is reported
        if len(d) < 6:
            p, stat = np.nan, np.nan
        else:
            stat, p = stats.wilcoxon(M[a], M[b], zero_method="wilcox", alternative="two-sided")
        n = len(d)
        # matched-pairs rank-biserial correlation
        if n:
            ranks = stats.rankdata(np.abs(d))
            r = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
        else:
            r = 0.0
        rows.append(dict(a=a, b=b, mean_diff=float((M[a] - M[b]).mean()), median_diff=float((M[a] - M[b]).median()),
                         wins=int((M[a] > M[b]).sum()), ties=int((M[a] == M[b]).sum()), losses=int((M[a] < M[b]).sum()),
                         effect_r=float(r), p=p))
    out = pd.DataFrame(rows)
    # Holm correction: many pairs are tested at once, so the p-values are adjusted to keep the family-wise error at alpha
    ok = out.p.notna()
    out["p_holm"] = np.nan
    if ok.any():
        out.loc[ok, "p_holm"] = multipletests(out.loc[ok, "p"], method="holm")[1]
    out["significant"] = out.p_holm < alpha
    return out


def vs_random(df: pd.DataFrame, metric: str = "auroc", alpha: float = 0.05) -> pd.DataFrame:
    """Is every method better than chance?  One-sided Wilcoxon of (metric - random baseline) > 0 over data sets."""
    M = score_matrix(df, metric)
    if "random" not in M.columns:
        raise ValueError("random baseline missing")
    rows = []
    for m in M.columns:
        if m == "random":
            continue
        d = (M[m] - M["random"]).to_numpy()
        p = stats.wilcoxon(d, alternative="greater")[1] if np.any(d != 0) and len(d) >= 6 else np.nan
        rows.append(dict(method=m, mean=float(M[m].mean()), random=float(M["random"].mean()), mean_gain=float(d.mean()),
                         frac_datasets_above=float((d > 0).mean()), p=p))
    out = pd.DataFrame(rows)
    ok = out.p.notna()
    out["p_holm"] = np.nan
    out.loc[ok, "p_holm"] = multipletests(out.loc[ok, "p"], method="holm")[1]
    out["better_than_random"] = out.p_holm < alpha
    return out.sort_values("mean", ascending=False)


def bootstrap_ci(values, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI: resample the values with replacement ``n_boot`` times."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cluster_bootstrap_ci(M: pd.DataFrame, clusters, n_boot: int = 4000, alpha: float = 0.05,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """CI of the column means of ``M`` (rows = data sets / runs) that resamples whole CLUSTERS of rows, e.g. the runs
    of one data set, which share cells and scores and are therefore not independent."""
    labels = np.asarray(list(clusters))
    uniq = list(dict.fromkeys(labels))
    X = M.to_numpy(dtype=float)
    # per cluster: sum of its rows and number of rows; a bootstrap draw picks whole clusters, the mean is sum / count
    sums = np.stack([X[labels == u].sum(0) for u in uniq])
    cnt = np.array([(labels == u).sum() for u in uniq], dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[draws].sum(1) / cnt[draws].sum(1)[:, None]
    return np.quantile(means, alpha / 2, axis=0), np.quantile(means, 1 - alpha / 2, axis=0)


def summary_table(df: pd.DataFrame, metric: str, methods: list[str] | None = None, cluster=None) -> pd.DataFrame:
    """Mean, 95% bootstrap CI, median and average rank per method.  ``cluster`` (data set name -> cluster label)
    switches to a cluster bootstrap: rows of one cluster are resampled together."""
    M = score_matrix(df, metric, methods)
    ranks = average_ranks(M)
    if cluster is not None and len(M):
        c_lo, c_hi = cluster_bootstrap_ci(M, [cluster(i) for i in M.index])
    rows = []
    for j, m in enumerate(M.columns):
        mean, lo, hi = bootstrap_ci(M[m])
        if cluster is not None:
            lo, hi = float(c_lo[j]), float(c_hi[j])
        rows.append(dict(method=m, mean=mean, ci_low=lo, ci_high=hi, median=float(M[m].median()), avg_rank=float(ranks[m])))
    return pd.DataFrame(rows).sort_values("avg_rank").reset_index(drop=True)


def best_of_group(M: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Per data set, the best member of each method group (e.g. foundation-model vs classical).  Optimistic by
    construction -- reported as an upper bound only."""
    out = {g: M[[c for c in cols if c in M.columns]].max(1) for g, cols in groups.items()}
    return pd.DataFrame(out)
