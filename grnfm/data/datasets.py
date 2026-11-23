"""Dataset container, BEELINE-format I/O, and the registry that builds all benchmark data sets.

Data sources that work offline (everything is generated or taken from files shipped with the project):

* BoolODE-style simulations of the six BEELINE synthetic and four curated Boolean models
  (``grnfm.data.boolode_sim``) -- same protocol as the BEELINE benchmark.
* SERGIO "De-noised" data sets (100 / 400 genes, Dibaeinia & Sinha 2020) to which technical noise
  (library size, outlier genes, logistic dropout, UMI sampling) is added here.
* Real BEELINE experimental data sets (hESC, hHep, mDC, mESC, mHSC-E/GM/L) if the user downloads
  them (see ``scripts/download_real_data.sh``) -- loader: :func:`load_beeline_real`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import boolode_sim as bs
from .preprocess import normalize_expression


@dataclass
class GRNDataset:
    name: str
    family: str                       # network family, e.g. "LI", "HSC", "DS1"
    kind: str                         # boolode-synthetic | boolode-curated | sergio | real
    genes: list
    X: np.ndarray                     # raw expression, cells x genes
    tfs: list                         # candidate regulators
    truth: pd.DataFrame               # columns Gene1 (regulator), Gene2 (target), Type
    pseudotime: np.ndarray | None = None
    norm: str = "log1p"               # normalisation used for model input
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- derived views
    @property
    def n_cells(self) -> int:
        return self.X.shape[0]

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def gene_index(self) -> dict:
        return {g: i for i, g in enumerate(self.genes)}

    @property
    def tf_idx(self) -> np.ndarray:
        gi = self.gene_index
        return np.array([gi[t] for t in self.tfs if t in gi])

    @property
    def logX(self) -> np.ndarray:
        """Normalised (log-scale) expression used by every method."""
        return normalize_expression(self.X, self.norm)

    def truth_matrix(self) -> np.ndarray:
        """Binary (n_tf x n_gene) matrix of true TF->target edges; self loops removed."""
        gi = self.gene_index
        tf_pos = {t: i for i, t in enumerate(self.tfs)}
        M = np.zeros((len(self.tfs), self.n_genes), dtype=np.int8)
        for a, b in zip(self.truth["Gene1"], self.truth["Gene2"]):
            if a in tf_pos and b in gi and a != b:
                M[tf_pos[a], gi[b]] = 1
        return M

    def candidate_mask(self) -> np.ndarray:
        """Boolean (n_tf x n_gene) mask of evaluable pairs (no self loops)."""
        gi = self.gene_index
        mask = np.ones((len(self.tfs), self.n_genes), dtype=bool)
        for i, t in enumerate(self.tfs):
            mask[i, gi[t]] = False
        return mask

    def summary(self) -> dict:
        M = self.truth_matrix()
        return dict(name=self.name, family=self.family, kind=self.kind, cells=self.n_cells, genes=self.n_genes,
                    tfs=len(self.tfs), true_edges=int(M.sum()),
                    density=float(M.sum() / max(1, self.candidate_mask().sum())), norm=self.norm, **self.meta)

    def subsample_cells(self, n: int, seed: int = 0) -> "GRNDataset":
        if n >= self.n_cells:
            return self
        idx = np.sort(np.random.default_rng(seed).choice(self.n_cells, n, replace=False))
        pt = None if self.pseudotime is None else self.pseudotime[idx]
        return GRNDataset(self.name, self.family, self.kind, self.genes, self.X[idx], self.tfs, self.truth, pt,
                          self.norm, dict(self.meta))


# --------------------------------------------------------------------------------- I/O
def save_dataset(ds: GRNDataset, root: str) -> str:
    d = os.path.join(root, ds.name)
    os.makedirs(d, exist_ok=True)
    big = ds.n_cells * ds.n_genes > 300_000
    expr = pd.DataFrame(ds.X.T, index=ds.genes, columns=[f"C{i}" for i in range(ds.n_cells)])
    expr.to_csv(os.path.join(d, "ExpressionData.csv" + (".gz" if big else "")), float_format="%.5g")
    ds.truth.to_csv(os.path.join(d, "refNetwork.csv"), index=False)
    pd.Series(ds.tfs, name="TF").to_csv(os.path.join(d, "TFs.csv"), index=False)
    if ds.pseudotime is not None:
        pd.DataFrame({"PseudoTime": ds.pseudotime}, index=expr.columns).to_csv(os.path.join(d, "PseudoTime.csv"))
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(dict(name=ds.name, family=ds.family, kind=ds.kind, norm=ds.norm, meta=ds.meta), fh, indent=1)
    return d


def load_dataset(d: str) -> GRNDataset:
    meta = json.load(open(os.path.join(d, "meta.json")))
    f = os.path.join(d, "ExpressionData.csv")
    f = f if os.path.exists(f) else f + ".gz"
    expr = pd.read_csv(f, index_col=0)
    truth = pd.read_csv(os.path.join(d, "refNetwork.csv"))
    tfs = pd.read_csv(os.path.join(d, "TFs.csv"))["TF"].tolist()
    pt = None
    pf = os.path.join(d, "PseudoTime.csv")
    if os.path.exists(pf):
        pt = pd.read_csv(pf, index_col=0)["PseudoTime"].to_numpy()
    return GRNDataset(meta["name"], meta["family"], meta["kind"], expr.index.tolist(), expr.to_numpy().T.copy(), tfs,
                      truth, pt, meta.get("norm", "log1p"), meta.get("meta", {}))


def load_beeline_dir(d: str, name: str | None = None, family: str | None = None) -> GRNDataset:
    """Load a *BEELINE-format* directory: ExpressionData.csv (genes x cells) + refNetwork.csv [+ PseudoTime.csv].

    All genes are treated as candidate regulators (the convention BEELINE uses for synthetic / curated data)."""
    expr = pd.read_csv(os.path.join(d, "ExpressionData.csv"), index_col=0)
    truth = pd.read_csv(os.path.join(d, "refNetwork.csv"))
    pt = None
    pf = os.path.join(d, "PseudoTime.csv")
    if os.path.exists(pf):
        pt = pd.read_csv(pf, index_col=0).iloc[:, 0].to_numpy(dtype=float)
    name = name or os.path.basename(os.path.normpath(d))
    return GRNDataset(name, family or name, "boolode-synthetic", expr.index.tolist(), expr.to_numpy().T.copy(),
                      expr.index.tolist(), truth, pt)


def load_beeline_real(root: str, dataset: str = "hESC", network: str = "ChIP-seq", n_top_genes: int = 500,
                      species: str | None = None) -> GRNDataset:
    """Load one *real* BEELINE experimental data set from the Zenodo archive (doi:10.5281/zenodo.3701939).

    Expected layout (as in the archive)::

        <root>/inputs/scRNA-Seq/<dataset>/ExpressionData.csv     genes x cells
        <root>/inputs/scRNA-Seq/<dataset>/GeneOrdering.csv       variance p-values (optional)
        <root>/inputs/scRNA-Seq/<dataset>/PseudoTime.csv         (optional)
        <root>/inputs/Networks/<human|mouse>/<dataset>-<network>-network.csv   (regulator,target)
        <root>/inputs/Networks/<human|mouse>-tfs.csv

    ``network`` is one of ``ChIP-seq`` | ``Non-specific-ChIP-seq`` | ``STRING`` | ``lofgof``.  Following BEELINE,
    the genes are the ``n_top_genes`` most variable ones plus all variable TFs.
    """
    species = species or ("human" if dataset.startswith("h") else "mouse")
    sdir = os.path.join(root, "inputs", "scRNA-Seq", dataset)
    expr = pd.read_csv(os.path.join(sdir, "ExpressionData.csv"), index_col=0)
    gof = os.path.join(sdir, "GeneOrdering.csv")
    if os.path.exists(gof):
        go = pd.read_csv(gof, index_col=0)
        pcol = [c for c in go.columns if "pval" in c.lower() or "p-val" in c.lower() or "p_val" in c.lower()]
        order = go[pcol[0]].sort_values().index.tolist() if pcol else go.index.tolist()
        var_genes = [g for g in order if g in expr.index]
    else:
        var_genes = expr.var(axis=1).sort_values(ascending=False).index.tolist()
    ndir = os.path.join(root, "inputs", "Networks")
    tfs_all = pd.read_csv(os.path.join(ndir, f"{species}-tfs.csv")).iloc[:, 0].astype(str).tolist()
    tf_set = set(tfs_all)
    prefix = {"ChIP-seq": f"{dataset}-ChIP-seq-network.csv",
              "Non-specific-ChIP-seq": "Non-specific-ChIP-seq-network.csv",
              "STRING": f"STRING-network-{species}.csv" if species == "human" else "mouse-STRING-network.csv",
              "lofgof": "mESC-lofgof-network.csv"}[network]
    truth = pd.read_csv(os.path.join(ndir, species, prefix))
    truth = truth.rename(columns={truth.columns[0]: "Gene1", truth.columns[1]: "Gene2"})
    truth["Type"] = truth.get("Type", "+")
    genes = [g for g in var_genes if g in tf_set][:]
    others = [g for g in var_genes if g not in tf_set][:n_top_genes]
    genes = list(dict.fromkeys(genes + others))
    tfs = [g for g in genes if g in tf_set]
    truth = truth[truth["Gene1"].isin(tfs) & truth["Gene2"].isin(genes)].drop_duplicates(["Gene1", "Gene2"])
    pt = None
    pf = os.path.join(sdir, "PseudoTime.csv")
    if os.path.exists(pf):
        pt = pd.read_csv(pf, index_col=0).iloc[:, 0].to_numpy(dtype=float)
    return GRNDataset(f"{dataset}_{network}", dataset, "real", genes, expr.loc[genes].to_numpy().T.copy(), tfs,
                      truth, pt, "cpm_log1p" if species else "log1p", dict(species=species, network=network))


# ----------------------------------------------------------------------- BoolODE builders
def build_boolode(family: str, rep: int = 0, n_cells: int = 1000, dropout: float = 0.0, seed_base: int = 1000) -> GRNDataset:
    table = {**bs.SYNTHETIC, **bs.CURATED}
    model_name, tmax = table[family]
    seed = seed_base + 97 * rep + sum(map(ord, family))
    genes, times, traj = bs.simulate_trajectories(model_name, n_cells=int(n_cells * 1.0), tmax=tmax, seed=seed)
    Xdf, pt = bs.sample_cells(genes, times, traj, n_cells, seed=seed + 1)
    X = Xdf.to_numpy()
    if dropout > 0:
        X = bs.apply_dropout(X, cutoff_q=dropout, prob=dropout, seed=seed + 2)
    truth = bs.load_model(model_name).reference_network()
    kind = "boolode-synthetic" if family in bs.SYNTHETIC else "boolode-curated"
    suffix = f"_c{n_cells}" + (f"_d{int(dropout * 100)}" if dropout else "")
    return GRNDataset(f"{family}_r{rep}{suffix}", family, kind, genes, X, list(genes), truth, pt.to_numpy(), "log1p",
                      dict(rep=rep, dropout=dropout, simulator="BoolODE-style"))


# ----------------------------------------------------------------------- SERGIO builders
SERGIO_SETS = {
    "DS1": "De-noised_100G_9T_300cPerT_4_DS1",
    "DS2": "De-noised_400G_9T_300cPerT_5_DS2",
    "DS3": "De-noised_1200G_9T_300cPerT_6_DS3",
}


def add_technical_noise(expr: np.ndarray, seed: int = 0, outlier_prob: float = 0.01, lib_sigma: float = 0.4,
                        dropout_shape: float = 2.0, dropout_percentile: float = 40.0, umi: bool = True) -> np.ndarray:
    """SERGIO-style technical noise on a clean (cells x genes) matrix (Dibaeinia & Sinha, Cell Systems 2020).

    outlier genes -> library-size effect -> logistic dropout (low expression dropped more) -> Poisson UMI counts."""
    rng = np.random.default_rng(seed)
    X = expr.copy().astype(float)
    n, g = X.shape
    out = rng.random(g) < outlier_prob
    X[:, out] *= rng.lognormal(0.8, 1.0, size=(1, int(out.sum())))
    tot = X.sum(1, keepdims=True)
    lib = rng.lognormal(np.log(np.median(tot)), lib_sigma, size=(n, 1))
    X = X / np.clip(tot, 1e-9, None) * lib
    if dropout_percentile is not None and dropout_percentile > 0:
        lx = np.log1p(X)
        x0 = np.percentile(lx[X > 0], dropout_percentile)
        keep = 1.0 / (1.0 + np.exp(-dropout_shape * (lx - x0)))
        X = X * (rng.random(X.shape) < keep)
    if umi:
        X = rng.poisson(X).astype(float)
    return X


def build_sergio(family: str, rep: int = 0, root: str | None = None, n_cells: int = 1000, noise: str = "noisy",
                 max_genes: int | None = None) -> GRNDataset:
    """SERGIO DS1/DS2/DS3.  ``root`` points to the cloned SERGIO ``data_sets`` directory."""
    root = root or os.environ.get("SERGIO_DATA", "")
    d = os.path.join(root, SERGIO_SETS[family])
    clean = pd.read_csv(os.path.join(d, f"simulated_noNoise_{rep}.csv"), index_col=0)
    gt = pd.read_csv(os.path.join(d, "gt_GRN.csv"), header=None).astype(int)
    genes = [f"G{i}" for i in range(clean.shape[0])]
    X = clean.to_numpy().T                                       # cells x genes
    seed = 5000 + 13 * rep + sum(map(ord, family))
    idx = np.random.default_rng(seed).permutation(X.shape[0])[: min(n_cells, X.shape[0])]   # shuffled cell order
    X = X[idx]
    cell_type = (idx // 300).astype(float) / 8.0                 # 9 cell types x 300 cells per type
    if noise == "noisy":
        X = add_technical_noise(X, seed=seed)
    truth = pd.DataFrame({"Gene1": [f"G{a}" for a in gt[0]], "Gene2": [f"G{b}" for b in gt[1]], "Type": "+/-"})
    tfs = sorted(set(truth["Gene1"]), key=lambda s: int(s[1:]))
    ds = GRNDataset(f"{family}_r{rep}" + ("" if noise == "noisy" else "_clean"), family, "sergio", genes, X, tfs, truth,
                    cell_type, "cpm_log1p" if noise == "noisy" else "log1p",
                    dict(rep=rep, noise=noise, simulator="SERGIO"))
    return ds


# ------------------------------------------------------------------------------ registry
def benchmark_specs(cfg: dict) -> list[dict]:
    """Specification list of the main benchmark (see configs/default.yaml)."""
    specs = []
    for fam in cfg["synthetic"]:
        for r in range(cfg["replicates"]):
            specs.append(dict(source="boolode", family=fam, rep=r, n_cells=cfg["n_cells"]))
    for fam in cfg["curated"]:
        for r in range(cfg["replicates"]):
            specs.append(dict(source="boolode", family=fam, rep=r, n_cells=cfg["n_cells"]))
    for fam, reps in cfg.get("sergio", {}).items():
        for r in range(reps):
            specs.append(dict(source="sergio", family=fam, rep=r, n_cells=cfg.get("sergio_cells", 1000)))
    return specs


def build_from_spec(spec: dict, sergio_root: str | None = None) -> GRNDataset:
    if spec["source"] == "boolode":
        return build_boolode(spec["family"], spec["rep"], spec["n_cells"], spec.get("dropout", 0.0))
    return build_sergio(spec["family"], spec["rep"], sergio_root, spec["n_cells"], spec.get("noise", "noisy"))
