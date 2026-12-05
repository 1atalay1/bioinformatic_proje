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
    # optional full transcriptome of the same cells (real data only): Geneformer ranks a cell over *all* its genes,
    # not only over the evaluated panel.  Not written by save_dataset.
    X_context: np.ndarray | None = None
    context_genes: list | None = None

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
        """Boolean (n_tf x n_gene) mask of evaluable pairs (no self loops).

        If ``meta`` holds ``eval_regulators`` / ``eval_targets`` (real BEELINE data, see :func:`load_beeline_real`)
        the pairs are further restricted to that edge universe."""
        gi = self.gene_index
        mask = np.ones((len(self.tfs), self.n_genes), dtype=bool)
        for i, t in enumerate(self.tfs):
            mask[i, gi[t]] = False
        regs, tgts = self.meta.get("eval_regulators"), self.meta.get("eval_targets")
        if regs is not None:
            mask &= np.isin(np.asarray(self.tfs, dtype=object), list(regs))[:, None]
        if tgts is not None:
            mask &= np.isin(np.asarray(self.genes, dtype=object), list(tgts))[None, :]
        return mask

    def eval_tf_rows(self) -> np.ndarray:
        """Positions (into ``tfs``) of the regulators that have at least one evaluable pair."""
        return np.flatnonzero(self.candidate_mask().any(1))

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
        ctx = None if self.X_context is None else self.X_context[idx]
        return GRNDataset(self.name, self.family, self.kind, self.genes, self.X[idx], self.tfs, self.truth, pt,
                          self.norm, dict(self.meta), ctx, self.context_genes)

    def subset_genes(self, keep: list[int]) -> "GRNDataset":
        """Data set restricted to the genes at positions ``keep`` (TFs and reference edges follow)."""
        genes = [self.genes[i] for i in keep]
        gs = set(genes)
        tfs = [t for t in self.tfs if t in gs]
        truth = self.truth[self.truth.Gene1.isin(tfs) & self.truth.Gene2.isin(gs)]
        return GRNDataset(self.name, self.family, self.kind, genes, self.X[:, keep], tfs, truth, self.pseudotime,
                          self.norm, dict(self.meta), self.X_context, self.context_genes)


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


# ------------------------------------------------------------------ real BEELINE experimental data (Zenodo)
BEELINE_DATASETS = ("hESC", "hHep", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L")
BEELINE_NETWORKS = ("ChIP-seq", "Non-specific-ChIP-seq", "STRING", "lofgof")
# cell-type specific ChIP-seq networks as named in BEELINE-Networks.zip (hHep uses the HepG2 cell line; the three
# mHSC data sets share one network)
_CHIP_FILE = {"hESC": "hESC", "hHep": "HepG2", "mDC": "mDC", "mESC": "mESC",
              "mHSC-E": "mHSC", "mHSC-GM": "mHSC", "mHSC-L": "mHSC"}


def _find_file(root: str, *rels: str) -> str:
    """First of the candidate paths ``root/rel`` that exists or, if the archives were unpacked one level deeper,
    ``root/**/rel`` (case-insensitive on the file name)."""
    import glob
    for rel in rels:
        direct = os.path.join(root, rel)
        if os.path.exists(direct):
            return direct
    for rel in rels:
        head, tail = os.path.split(rel)
        for d in [os.path.join(root, head)] + sorted(glob.glob(os.path.join(root, "**", head), recursive=True)):
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.lower() == tail.lower():
                        return os.path.join(d, f)
    raise FileNotFoundError(f"none of {list(rels)} found under {root} "
                            "(unpack BEELINE-data.zip and BEELINE-Networks.zip there)")


def detect_expression_scale(values: np.ndarray, input_scale: str = "auto") -> str:
    """'counts' for non-negative integer matrices, otherwise the log scale of log(x + 1) values.

    BEELINE's ExpressionData.csv files are NOT raw counts: "if the publication did not provide normalized expression
    values, we log-transformed the TPM or FPKM counts using a pseudocount of 1" (Pratapa et al. 2020, Methods).
    The base of the logarithm is not stated; log2 is assumed unless ``input_scale`` says otherwise.  The base only
    matters for Geneformer, which needs linear values (see :func:`grnfm.data.preprocess.to_linear`)."""
    if input_scale != "auto":
        return input_scale
    v = values[np.isfinite(values)]
    if v.size and v.min() >= 0 and np.allclose(v, np.round(v)) and v.max() > 30:
        return "counts"
    return "log2"


def _case_map(expr_genes: pd.Index, *name_lists: pd.Series):
    """``None`` when the names of ``name_lists`` (TF list, network genes) match the expression data as written, as in
    BEELINE (exact matching).  When a list matches far better ignoring upper/lower case (a data set spelling ``SOX2``,
    the mouse TF list and networks ``Sox2``: exact matching finds nothing), a function giving each name in the
    expression data's spelling (exact spelling first, then ignoring case; unknown names unchanged)."""
    exact = set(expr_genes)
    upper = {}
    for g in expr_genes:
        upper.setdefault(g.upper(), g)

    def spell(g: str) -> str:
        return g if g in exact else upper.get(g.upper(), g)

    for names in name_lists:
        n_exact, n_any = int(names.isin(exact).sum()), int(names.str.upper().isin(upper).sum())
        if n_any > 2 * n_exact:
            return spell
    return None


def load_beeline_real(root: str, dataset: str = "hESC", network: str = "ChIP-seq", n_top_genes: int = 500,
                      species: str | None = None, pval: float = 0.01, bonferroni: bool = True,
                      eval_universe: str = "beeline", input_scale: str = "auto", keep_context: bool = True,
                      verbose: bool = True) -> GRNDataset:
    """Load one *real* BEELINE experimental data set (Zenodo doi:10.5281/zenodo.3701939).

    Layout of the two archives (verified against Zenodo), both unpacked into ``root``::

        <root>/.../inputs/scRNA-Seq/<dataset>/ExpressionData.csv      genes x cells, log(TPM/FPKM + 1) values
        <root>/.../inputs/scRNA-Seq/<dataset>/GeneOrdering.csv        col 1 = p-value, col 2 = variance
        <root>/.../inputs/scRNA-Seq/<dataset>/PseudoTime.csv          (optional)
        <root>/{human,mouse}-tfs.csv, README.txt                       (top level of BEELINE-Networks.zip)
        <root>/.../Networks/human/{hESC,HepG2}-ChIP-seq-network.csv, Non-specific-ChIP-seq-network.csv, STRING-network.csv
        <root>/.../Networks/mouse/{mDC,mESC,mHSC}-ChIP-seq-network.csv, Non-Specific-ChIP-seq-network.csv,
                                  STRING-network.csv, mESC-lofgof-network.csv

    Gene selection = BEELINE's ``utils/generateExpInputs.py``: genes sorted by p-value, kept if p < ``pval`` /
    #genes (Bonferroni), all TFs that pass the cutoff, plus the ``n_top_genes`` non-TF genes with the highest
    variance; the reference network is restricted to edges between selected genes (no self loops, no duplicates).

    ``eval_universe``
        ``"beeline"`` (default) - BEELINE's TF-edge universe (``BLEval/EarlyPrecision.py``): candidate pairs are
            (regulators of the filtered reference network) x (genes of the filtered reference network).  Every such
            regulator becomes a candidate regulator of the data set even if it is not on the TF list.
        ``"all"`` - every (TF on the TF list) x (panel gene) pair.

    The expression values are already log-scaled, so ``norm="none"`` (no second normalisation).  ``X_context``
    holds the full transcriptome of the cells for Geneformer's rank-value encoding (``keep_context``)."""
    if eval_universe not in ("beeline", "all"):
        raise ValueError(eval_universe)
    if network not in BEELINE_NETWORKS:
        raise ValueError(f"network must be one of {BEELINE_NETWORKS}")
    species = species or ("human" if dataset.startswith("h") else "mouse")
    log = print if verbose else (lambda *a, **k: None)
    efile = _find_file(root, os.path.join("scRNA-Seq", dataset, "ExpressionData.csv"))
    sdir = os.path.dirname(efile)
    expr = pd.read_csv(efile, index_col=0)
    expr.index = expr.index.astype(str)
    expr = expr[~expr.index.duplicated()]
    # ---- gene selection (BEELINE generateExpInputs.py)
    gof = os.path.join(sdir, "GeneOrdering.csv")
    # the TF lists sit at the top of BEELINE-Networks.zip, next to the Networks/ folder (not inside it)
    tf_list = pd.read_csv(_find_file(root, f"{species}-tfs.csv", os.path.join("Networks", f"{species}-tfs.csv")))
    tf_list = tf_list.iloc[:, 0].astype(str)
    fname = {"ChIP-seq": f"{_CHIP_FILE.get(dataset, dataset)}-ChIP-seq-network.csv",
             "Non-specific-ChIP-seq": "Non-specific-ChIP-seq-network.csv",
             "STRING": "STRING-network.csv",
             "lofgof": "mESC-lofgof-network.csv"}[network]
    if network == "lofgof" and dataset != "mESC":
        raise ValueError("the lofgof reference network exists only for mESC")
    truth = pd.read_csv(_find_file(root, os.path.join("Networks", species, fname)))
    truth = truth.rename(columns={truth.columns[0]: "Gene1", truth.columns[1]: "Gene2"})
    truth["Gene1"], truth["Gene2"] = truth["Gene1"].astype(str), truth["Gene2"].astype(str)
    raw_names = dict(expression=list(expr.index[:5]), tf_list=list(tf_list[:5]), network=list(truth.Gene1[:5]))
    spell = _case_map(expr.index, tf_list, pd.concat([truth.Gene1, truth.Gene2]).drop_duplicates())
    if spell is not None:
        log(f"  {dataset}: the expression data spell gene names in another case than the TF list / networks "
            f"(e.g. {raw_names['expression'][:3]} vs {raw_names['tf_list'][:3]}) -> names matched ignoring case")
        tf_list, truth["Gene1"], truth["Gene2"] = tf_list.map(spell), truth.Gene1.map(spell), truth.Gene2.map(spell)
    tfs_all = set(tf_list[tf_list.isin(expr.index)])
    if os.path.exists(gof):
        go = pd.read_csv(gof, index_col=0)
        go.index = go.index.astype(str)
        go = go[go.index.isin(expr.index) & ~go.index.duplicated()]
        go = go.sort_values(go.columns[0], kind="stable")
        if pval:
            cut = pval / len(go) if bonferroni else pval
            go = go[go[go.columns[0]] < cut]
        var_tfs = set(go.index) & tfs_all
        rest = go.drop(index=list(var_tfs))
        if len(rest.columns) >= 2:
            rest = rest.sort_values(rest.columns[1], ascending=False, kind="stable")
        else:
            log("  GeneOrdering.csv has no variance column -> non-TF genes taken in p-value order")
        others = list(rest.index[:n_top_genes])
    else:
        log("  WARNING: no GeneOrdering.csv -> genes ranked by variance, no significance filter")
        order = expr.var(axis=1).sort_values(ascending=False, kind="stable").index
        var_tfs = set(order) & tfs_all
        others = [g for g in order if g not in var_tfs][:n_top_genes]
    genes = sorted(set(others) | var_tfs)
    # ---- reference network (read above)
    gs = set(genes)
    truth = truth[truth.Gene1.isin(gs) & truth.Gene2.isin(gs) & (truth.Gene1 != truth.Gene2)]
    truth = truth.drop_duplicates(["Gene1", "Gene2"]).reset_index(drop=True)
    if "Type" not in truth.columns:
        truth["Type"] = "+"
    meta = dict(species=species, network=network, n_top_genes=n_top_genes, eval_universe=eval_universe,
                n_variable_tfs=len(var_tfs))
    if eval_universe == "beeline":
        regs = set(truth.Gene1)
        meta["eval_regulators"] = sorted(regs)
        meta["eval_targets"] = sorted(regs | set(truth.Gene2))
        tfs = [g for g in genes if g in var_tfs or g in regs]
    else:
        tfs = [g for g in genes if g in var_tfs]
        truth = truth[truth.Gene1.isin(tfs)].reset_index(drop=True)
    if not tfs:
        raise ValueError(f"{dataset} / {network}: no regulator of the TF list or of the reference network is among the "
                         f"{len(genes)} selected genes - do the gene names of the files match?  First names: {raw_names}")
    # ---- expression scale
    scale = detect_expression_scale(expr.to_numpy(dtype=float), input_scale)
    meta["input_scale"] = scale
    norm = "cpm_log1p" if scale == "counts" else "none"     # log-scaled input must not be log-normalised again
    pt = None
    pf = os.path.join(sdir, "PseudoTime.csv")
    if os.path.exists(pf):
        pt = pd.read_csv(pf, index_col=0).reindex(expr.columns).iloc[:, 0].to_numpy(dtype=float)
    ds = GRNDataset(f"{dataset}_{network}_{n_top_genes}", dataset, "real", genes, expr.loc[genes].to_numpy(dtype=float).T.copy(),
                    tfs, truth, pt, norm, meta,
                    expr.to_numpy(dtype=float).T.copy() if keep_context else None,
                    expr.index.tolist() if keep_context else None)
    M = ds.candidate_mask()
    log(f"  {ds.name}: {ds.n_cells} cells, {len(var_tfs)} significant TFs + {len(others)} genes = {ds.n_genes} genes; "
        f"{len(tfs)} candidate regulators, {int(ds.truth_matrix()[M].sum())} reference edges in {int(M.sum())} "
        f"evaluable pairs (density {ds.truth_matrix()[M].mean():.3f}); input scale: {scale}")
    return ds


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
