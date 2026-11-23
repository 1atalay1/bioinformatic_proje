"""Classical GRN inference baselines (Osman's part).

All functions take the normalised expression matrix ``X`` (cells x genes), the TF column indices ``tf_idx`` and
return a score matrix ``S`` of shape (n_tf, n_genes); ``S[i, j]`` is the evidence for the edge  TF_i -> gene_j.

* Pearson / Spearman correlation (absolute value; undirected)
* Mutual information (equal-frequency binning with a Miller-Madow bias correction; undirected)
* GENIE3  (Huynh-Thu et al. 2010)  -- Random-Forest regression, one model per target gene
* GRNBoost2 (Moerman et al. 2019) -- stochastic gradient-boosting regression with early stopping
  (re-implemented on scikit-learn, same hyper-parameters as the ``arboreto`` package, which does not run with
  current dask/pandas versions)
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor


def _corr_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return A.T @ B / A.shape[0]


def pearson(X, tf_idx, **_):
    return np.abs(_corr_matrix(X[:, tf_idx], X))


def spearman(X, tf_idx, **_):
    R = np.apply_along_axis(rankdata, 0, X)
    return np.abs(_corr_matrix(R[:, tf_idx], R))


def mutual_information(X, tf_idx, n_bins: int | None = None, **_):
    n, g = X.shape
    n_bins = n_bins or int(max(3, round(np.sqrt(n / 5))))
    D = np.zeros(X.shape, dtype=np.int64)
    for j in range(g):                                  # equal-frequency discretisation
        r = rankdata(X[:, j], method="average") - 0.5        # tied values (e.g. dropout zeros) share one bin
        D[:, j] = np.clip((r * n_bins / n).astype(np.int64), 0, n_bins - 1)
    S = np.zeros((len(tf_idx), g))
    for a, i in enumerate(tf_idx):
        for j in range(g):
            joint = np.bincount(D[:, i] * n_bins + D[:, j], minlength=n_bins * n_bins).reshape(n_bins, n_bins) / n
            pi, pj = joint.sum(1), joint.sum(0)
            nz = joint > 0
            mi = (joint[nz] * np.log(joint[nz] / (pi[:, None] * pj[None, :])[nz])).sum()
            S[a, j] = max(0.0, mi - (n_bins - 1) ** 2 / (2 * n))            # Miller-Madow correction
    return S


# --------------------------------------------------------------------------- tree ensembles
def _std(y):
    s = y.std()
    return (y - y.mean()) / s if s > 0 else y - y.mean()


def _genie3_target(X, j, tf_idx, n_estimators, seed):
    reg = [k for k, t in enumerate(tf_idx) if t != j]
    out = np.zeros(len(tf_idx))
    if not reg:
        return out
    rf = RandomForestRegressor(n_estimators=n_estimators, max_features="sqrt", min_samples_leaf=1, n_jobs=1,
                               random_state=seed + j)
    rf.fit(X[:, tf_idx[reg]], _std(X[:, j]))
    imp = np.mean([t.tree_.compute_feature_importances(normalize=False) for t in rf.estimators_], axis=0)
    out[reg] = imp
    return out


def genie3(X, tf_idx, n_estimators: int = 300, seed: int = 0, n_jobs: int = 4, **_):
    """GENIE3: S[i, j] = importance of TF i in the Random-Forest model of gene j."""
    cols = Parallel(n_jobs=n_jobs)(delayed(_genie3_target)(X, j, tf_idx, n_estimators, seed) for j in range(X.shape[1]))
    return np.stack(cols, axis=1)


class _EarlyStop:
    """arboreto's OOB-based early stopping: stop when the mean OOB improvement of the last window is <= 0."""
    def __init__(self, window: int = 25):
        self.window = window

    def __call__(self, i, est, locals_):
        if i >= self.window and np.mean(est.oob_improvement_[i - self.window + 1: i + 1]) <= 0:
            return True
        return False


def _grnboost_target(X, j, tf_idx, n_estimators, seed):
    reg = [k for k, t in enumerate(tf_idx) if t != j]
    out = np.zeros(len(tf_idx))
    if not reg:
        return out
    gbm = GradientBoostingRegressor(learning_rate=0.01, n_estimators=n_estimators, max_features=0.1, subsample=0.9,
                                    max_depth=1, random_state=seed + j)
    gbm.fit(X[:, tf_idx[reg]], _std(X[:, j]), monitor=_EarlyStop(25))
    imp = np.zeros(len(reg))
    for est in gbm.estimators_[:, 0]:
        imp += est.tree_.compute_feature_importances(normalize=False)
    out[reg] = imp
    return out


def grnboost2(X, tf_idx, n_estimators: int = 500, seed: int = 0, n_jobs: int = 4, **_):
    """GRNBoost2: S[i, j] = summed gain of TF i in the boosted model of gene j."""
    cols = Parallel(n_jobs=n_jobs)(delayed(_grnboost_target)(X, j, tf_idx, n_estimators, seed) for j in range(X.shape[1]))
    return np.stack(cols, axis=1)


METHODS = {
    "pearson": pearson,
    "spearman": spearman,
    "mutual_info": mutual_information,
    "genie3": genie3,
    "grnboost2": grnboost2,
}


def run_baselines(X, tf_idx, methods=("pearson", "spearman", "mutual_info", "genie3", "grnboost2"), seed: int = 0,
                  genie3_trees: int = 300, grnboost_estimators: int = 500, n_jobs: int = 4) -> dict[str, np.ndarray]:
    out = {}
    for m in methods:
        kw = dict(seed=seed, n_jobs=n_jobs)
        if m == "genie3":
            kw["n_estimators"] = genie3_trees
        if m == "grnboost2":
            kw["n_estimators"] = grnboost_estimators
        out[m] = METHODS[m](X, tf_idx, **kw)
    rng = np.random.default_rng(seed)
    out["random"] = rng.random((len(tf_idx), X.shape[1]))
    return out


def trivial_predictors(X, tf_idx) -> dict[str, np.ndarray]:
    """Node-level 'null' predictors that know nothing about pairs: they expose confounds of pooled metrics.

    tf_expression     score(TF, g) = mean expression of the TF     (row constant)
    target_expression score(TF, g) = mean expression of gene g     (column constant)"""
    mu = X.mean(0)
    T, G = len(tf_idx), X.shape[1]
    return {"tf_expression": np.tile(mu[tf_idx][:, None], (1, G)), "target_expression": np.tile(mu[None, :], (T, 1))}
