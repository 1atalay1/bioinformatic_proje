#!/usr/bin/env python
"""Tables, statistics, figures and an interactive network explorer from the REAL-model runs.

Reads what ``scripts/run_official_fm.py`` wrote (one run = one BEELINE data set x reference network) and answers the
three questions of the project on real data:

  1. Do the released scGPT / Geneformer read-outs beat chance (the random baseline)?
  2. Do they beat their own UNTRAINED copy (``--random-init-control``)?  Only then is the signal learned knowledge.
  3. How do they compare with the classical methods (GENIE3, GRNBoost2, correlation, mutual information)?

    python scripts/analyze_official.py --results results_official

Outputs (default ``<results>/analysis/``)
  REPORT_official.txt              all tables and tests in plain text
  metrics_official_all.csv         every metric of every run (one row per run x method)
  summary_<metric>.csv             mean, 95% bootstrap CI and average rank per method
  released_vs_controls.csv         paired comparisons (released vs untrained copy / vs GENIE3 / vs random)
  top_edges.csv                    top-ranked edges per run and method, flagged by the reference network
  figures/*.png                    summary bars, heat maps, released-vs-untrained scatter, CD diagram
  interactive_network_real.html    the network explorer of results/interactive_network.html for the real data sets
  hybrid_summary.csv               the hybrid GNN (scripts/run_official_gnn.py, if it was run) vs its ablations,
                                   GENIE3 and scGPT attention
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grnfm.analysis import figures as F  # noqa: E402
from grnfm.analysis import stats as S  # noqa: E402
from grnfm.analysis.interactive import build_explorer  # noqa: E402
from grnfm.analysis.naming import CLASSICAL, GROUP_COLORS, INK2, group, pretty  # noqa: E402
from grnfm.data import datasets as D  # noqa: E402

READOUTS = [f"{m}_official_{r}" for m in ("scGPT", "Geneformer") for r in ("attn", "pert")]
CONTROLS = [f"{m}_official_randinit_{r}" for m in ("scGPT", "Geneformer") for r in ("attn", "pert")]
NULLS = ["tf_expression", "target_expression"]
GNN = ["gnn_hybrid", "gnn_prior_only", "gnn_fm_only", "gnn_gnn_graph_only", "gnn_hybrid_randomemb"]
METRICS = [("auroc", 0.5, "AUROC"), ("aupr_ratio", 1.0, "AUPR ratio"), ("epr", 1.0, "early precision ratio (EPR)"),
           ("auroc_pertf", 0.5, "within-TF AUROC")]
# well-known regulators of the two human data sets, for the biological reading of the top edges
KEY_TFS = {"hESC": ["NANOG", "POU5F1", "SOX2", "MYC", "OTX2", "ZIC2"],
           "hHep": ["HNF4A", "FOXA1", "FOXA2", "HNF1A", "CEBPA", "ONECUT1"]}


def _split_name(name: str):
    """'<data set>_<network>_<n genes>' (data set names have no '_')."""
    parts = name.split("_")
    if len(parts) < 3:
        return parts[0], "", ""
    return parts[0], "_".join(parts[1:-1]), parts[-1]


def _data_set(run: str) -> str:
    """Cluster of a run = its data set: the reference networks of one data set share its cells and the models' scores,
    so the runs of one data set are not independent and are resampled / tested together."""
    return _split_name(run)[0]


def by_data_set(M: pd.DataFrame) -> pd.DataFrame:
    """Runs x methods -> data sets x methods (mean over the networks of each data set)."""
    return M.groupby([_data_set(i) for i in M.index]).mean()


def load_metrics(res: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(res, "*_metrics.csv")))
    if not files:
        sys.exit(f"no *_metrics.csv in {res} - run scripts/run_official_fm.py first")
    files += sorted(glob.glob(os.path.join(res, "hybrid", "*_metrics.csv")))     # scripts/run_official_gnn.py
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sp = df.dataset.map(_split_name)
    df["cell_type"] = [s[0] for s in sp]
    df["network"] = [s[1] for s in sp]
    df["species"] = np.where(df.cell_type.str.startswith("m"), "mouse", "human")
    return df


def _present(df, methods):
    return [m for m in methods if m in set(df.method)]


def _table(T: pd.DataFrame, floatfmt=3) -> str:
    T = T.copy()
    if "method" in T.columns:
        T["method"] = [pretty(m) for m in T.method]
    return T.round(floatfmt).to_string(index=False)


def paired(df, metric, a, b):
    """Paired comparison of methods a and b (two-sided Wilcoxon, needs >= 6 pairs): over the DATA SETS (mean of the
    runs of each data set; the valid test, ``p_datasets``) and, for reference, over the runs (``p_runs``, optimistic
    because the runs of one data set are not independent)."""
    M = S.score_matrix(df, metric, [a, b])
    if a not in M.columns or b not in M.columns or M.empty:
        return None
    r = S.pairwise_wilcoxon(M, reference=a).iloc[0].to_dict()
    G = by_data_set(M)
    g = S.pairwise_wilcoxon(G, reference=a).iloc[0].to_dict()
    return dict(metric=metric, a=a, b=b, datasets=len(G), ds_wins=g["wins"], ds_losses=g["losses"], p_datasets=g["p"],
                runs=len(M), mean_a=float(M[a].mean()), mean_b=float(M[b].mean()), mean_diff=r["mean_diff"],
                wins=r["wins"], losses=r["losses"], effect_r=r["effect_r"], p_runs=r["p"])


def vs_random_by_data_set(df, metric: str = "auroc") -> pd.DataFrame:
    """Data sets on which each method beats the random baseline, and a one-sided Wilcoxon over the data sets
    (uncorrected; with 7 data sets the smallest possible p is 0.008)."""
    from scipy import stats as st
    G = by_data_set(S.score_matrix(df, metric))
    rows = []
    for m in G.columns:
        if m == "random":
            continue
        d = (G[m] - G["random"]).to_numpy()
        p = st.wilcoxon(d, alternative="greater").pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
        rows.append(dict(method=m, datasets_above=f"{int((d > 0).sum())}/{len(d)}", p_datasets=p))
    return pd.DataFrame(rows)


def fig_released_vs_control(df, metric, chance, path):
    import matplotlib.pyplot as plt
    pairs = [(r, c) for r, c in zip(READOUTS, CONTROLS) if r in set(df.method) and c in set(df.method)]
    if not pairs:
        return None
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.0 * len(pairs), 3.2), squeeze=False)
    for ax, (r, c) in zip(axes[0], pairs):
        M = S.score_matrix(df, metric, [r, c])
        lo = min(M.values.min(), chance) - 0.03
        hi = max(M.values.max(), chance) + 0.03
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        ax.scatter(M[c], M[r], s=22, color=GROUP_COLORS[group(r)], edgecolor="white", linewidth=0.5, zorder=3)
        above = int((M[r] > M[c]).sum())
        ax.set_title(f"{pretty(r).split(' (')[0]}\n{above}/{len(M)} runs above the diagonal", fontsize=8.5)
        ax.set_xlabel(f"untrained copy: {metric.replace('_', ' ')}")
        ax.set_ylabel(f"released weights: {metric.replace('_', ' ')}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    fig.suptitle("Is the read-out learned?  Released checkpoint vs. the same architecture untrained", fontsize=10,
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return F._save(fig, path)


def top_edges(ds, scores: dict, methods, k=20):
    truth = ds.truth_matrix()
    mask = ds.candidate_mask()
    rows = []
    for m in methods:
        if m not in scores or scores[m].shape != truth.shape:
            continue
        s = np.where(mask, scores[m], -np.inf)
        order = np.argsort(-s, axis=None, kind="stable")[:k]
        for rank, flat in enumerate(order, 1):
            i, j = np.unravel_index(flat, s.shape)
            rows.append(dict(dataset=ds.name, method=m, rank=rank, regulator=ds.tfs[i], target=ds.genes[j],
                             score=float(scores[m][i, j]), in_reference=bool(truth[i, j])))
    return rows


def key_tf_lines(ds, scores, methods):
    """For the well-known regulators of the cell type: how many of their top-10 predicted targets are in the reference."""
    out = []
    truth, mask = ds.truth_matrix(), ds.candidate_mask()
    for tf in KEY_TFS.get(ds.family, []):
        if tf not in ds.tfs:
            continue
        i = ds.tfs.index(tf)
        n_true = int(truth[i][mask[i]].sum())
        parts = []
        for m in methods:
            if m not in scores:
                continue
            s = np.where(mask[i], scores[m][i], -np.inf)
            top = np.argsort(-s, kind="stable")[:10]
            parts.append(f"{pretty(m)}: {int(truth[i, top].sum())}/10")
        out.append(f"  {tf} ({n_true} reference targets in the panel): " + " | ".join(parts))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_official", help="--out directory of run_official_fm.py")
    ap.add_argument("--out", help="default: <results>/analysis")
    ap.add_argument("--top-k", type=int, default=20, help="edges per method in top_edges.csv")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = load_metrics(a.results)
    df.to_csv(os.path.join(out, "metrics_official_all.csv"), index=False)
    runs = sorted(df.dataset.unique())
    main_m = _present(df, CLASSICAL + READOUTS + ["random"])
    ctrl_m = _present(df, CONTROLS + NULLS)
    rep = ["REAL scGPT / Geneformer CHECKPOINTS ON THE REAL BEELINE DATA",
           "=" * 100,
           f"{len(runs)} runs (data set x reference network): " + ", ".join(runs),
           "Every method is scored on the same gene panel of a run (genes known to both models) and the same reference "
           "edges.\nMeans are over runs; rank 1 = best.  'untrained copy' = the same architecture with random weights "
           "(a read-out that does not beat it has\nnot learned anything).  The reference networks of one data set share "
           "its cells and the models' scores, so the runs of a data set are\nnot independent: 95% CIs resample whole data "
           "sets, and tests are done over the data sets (mean of their runs; with 7 data sets the\nsmallest two-sided "
           "Wilcoxon p is 0.016); tests over runs are shown for reference only.\n"]

    # ---- 1. main table per metric
    rep.append("\n1. MAIN COMPARISON\n" + "-" * 100)
    for metric, chance, label in METRICS:
        if metric not in df.columns:
            continue
        T = S.summary_table(df, metric, main_m + ctrl_m, cluster=_data_set)
        if T.empty:
            continue
        T.to_csv(os.path.join(out, f"summary_{metric}.csv"), index=False)
        rep.append(f"{label} (chance = {chance}):\n" + _table(T) + "\n")

    # ---- 2. learned?  released vs untrained copy; vs GENIE3; vs random
    rep.append("\n2. RELEASED WEIGHTS vs CONTROLS (paired two-sided Wilcoxon: p_datasets over the data sets = the valid test; "
               "p_runs over the runs, for reference)\n" + "-" * 100)
    prs = []
    for metric in ("auroc", "epr", "auroc_pertf"):
        for r, c in zip(READOUTS, CONTROLS):
            for b in (c, "genie3", "random"):
                x = paired(df, metric, r, b)
                if x:
                    prs.append(x)
    if prs:
        P = pd.DataFrame(prs)
        P.to_csv(os.path.join(out, "released_vs_controls.csv"), index=False)
        P2 = P.copy()
        P2["a"] = [pretty(m) for m in P2.a]
        P2["b"] = [pretty(m) for m in P2.b]
        rep.append(P2.round(3).to_string(index=False) + "\n")
    else:
        rep.append("  (no released-model read-outs in the results)\n")
    try:
        sub = df[df.method.isin(main_m + ctrl_m)]
        V = S.vs_random(sub, "auroc").rename(columns={"frac_datasets_above": "frac_runs_above"})
        V = V.merge(vs_random_by_data_set(sub, "auroc"), on="method", how="left")
        rep.append("Better than the random baseline? (AUROC; datasets_above / p_datasets: one-sided Wilcoxon over the data "
                   "sets, uncorrected;\np / p_holm / better_than_random: over the runs, Holm-corrected, for reference)\n"
                   + _table(V) + "\n")
    except ValueError:
        pass

    # ---- 3. by reference network and by species
    rep.append("\n3. BY REFERENCE NETWORK AND SPECIES (mean AUROC / mean EPR)\n" + "-" * 100)
    for col in ("network", "species"):
        for metric in ("auroc", "epr"):
            t = df[df.method.isin(main_m + CONTROLS)].pivot_table(index="method", columns=col, values=metric, aggfunc="mean")
            t.index = [pretty(m) for m in t.index]
            rep.append(f"{metric} by {col}:\n" + t.round(3).to_string() + "\n")

    # ---- 4. Friedman / Nemenyi over the main methods
    M = S.score_matrix(df, "auroc", main_m)
    G = by_data_set(M)
    rep.append("\n4. RANKING TEST (AUROC, main methods)\n" + "-" * 100)
    fr = S.friedman(G)
    if np.isfinite(fr.get("p", np.nan)):
        rep.append(f"Over the data sets (mean of their runs): Friedman p = {fr['p']:.3g} over {fr['n']} data sets and "
                   f"{fr['k']} methods; Nemenyi critical difference = {S.nemenyi_cd(fr['n'], fr['k']):.2f} (average ranks "
                   "closer than this are not significantly different)")
        rep.append(S.average_ranks(G).rename(index=pretty).round(2).to_string() + "\n")
    else:
        rep.append("  data-set level needs >= 3 data sets\n")
    fr_r = S.friedman(M)
    if np.isfinite(fr_r.get("p", np.nan)):
        rep.append(f"For reference, over the {fr_r['n']} runs (not independent): Friedman p = {fr_r['p']:.3g}, average ranks:")
        rep.append(S.average_ranks(M).rename(index=pretty).round(2).to_string() + "\n")

    # ---- figures
    made = []
    for metric, chance, label in METRICS[:3]:
        if len(S.score_matrix(df, metric, main_m)) >= 1:
            made.append(F.fig_summary(df, metric, main_m + _present(df, CONTROLS), os.path.join(fig_dir, f"real_{metric}_summary.png"),
                                      f"Real BEELINE data: {label} per method", chance=chance, cluster=_data_set))
    for metric, center, label in (("auroc", 0.5, "AUROC"), ("epr", 1.0, "EPR")):
        if len(S.score_matrix(df, metric, main_m)) >= 1:
            made.append(F.fig_heatmap(df, metric, main_m + _present(df, CONTROLS), os.path.join(fig_dir, f"real_heatmap_{metric}.png"),
                                      f"Real BEELINE data: {label} per run (data set x reference network)", center=center))
    for metric, chance in (("auroc", 0.5), ("epr", 1.0)):
        p = fig_released_vs_control(df, metric, chance, os.path.join(fig_dir, f"real_released_vs_untrained_{metric}.png"))
        if p:
            made.append(p)
    if len(G) >= 3 and G.shape[1] >= 3:
        gl = G.reset_index(names="dataset").melt(id_vars="dataset", var_name="method", value_name="auroc")
        made.append(F.fig_cd(gl, "auroc", main_m, os.path.join(fig_dir, "real_cd_auroc.png"),
                             f"Real BEELINE data: average rank by AUROC over the {len(G)} data sets"))

    # ---- interactive explorer + top edges + key regulators
    entries, edge_rows, bio = [], [], []
    show = _present(df, ["genie3", "pearson", "grnboost2"] + READOUTS + CONTROLS)
    for name in runs:
        z_path = os.path.join(a.results, "scores", f"{name}.npz")
        d_path = os.path.join(a.results, "datasets", name)
        if not (os.path.exists(z_path) and os.path.isdir(d_path)):
            continue
        ds = D.load_dataset(d_path)
        z = np.load(z_path)
        scores = {k[2:]: z[k] for k in z.files if k.startswith("S|")}
        if list(z["genes"]) != ds.genes:
            print(f"skip {name}: genes of scores and saved data set differ")
            continue
        truth, mask = ds.truth_matrix(), ds.candidate_mask()
        vm = [m for m in show if m in scores and scores[m].shape == truth.shape]
        edge_rows += top_edges(ds, scores, vm, a.top_k)
        if ds.family in KEY_TFS and name.split("_")[1] == "ChIP-seq":
            lines = key_tf_lines(ds, scores, [m for m in vm if m not in CONTROLS])
            if lines:
                bio += [f"[{name}]"] + lines
        # the explorer embeds the top-100 edges per method; list only the true edges needed to colour them
        top_pairs = set()
        for m in vm:
            s = np.where(mask, scores[m], -np.inf)
            for flat in np.argsort(-s, axis=None, kind="stable")[:100]:
                top_pairs.add(np.unravel_index(flat, s.shape))
        typ = ds.truth["Type"].astype(str) if "Type" in ds.truth.columns else [""] * len(ds.truth)
        sign = dict(zip(zip(ds.truth.Gene1, ds.truth.Gene2), typ))
        tlist = [[ds.tfs[i], ds.genes[j], sign.get((ds.tfs[i], ds.genes[j]), "")] for i, j in sorted(top_pairs) if truth[i, j]]
        rows = df[df.dataset == name].set_index("method")
        entries.append(dict(name=name, genes=ds.genes, tfs=ds.tfs, mask=mask, truth=tlist, scores={m: scores[m] for m in vm},
                            auroc={m: rows.auroc.get(m, np.nan) for m in vm},
                            aupr_ratio={m: rows.aupr_ratio.get(m, np.nan) for m in vm},
                            ntruth=int(truth[mask].sum()), hide_missed=True))
    if edge_rows:
        pd.DataFrame(edge_rows).to_csv(os.path.join(out, "top_edges.csv"), index=False)
        E = pd.DataFrame(edge_rows)
        prec = E.groupby(["method", "dataset"]).in_reference.mean().groupby("method").mean().sort_values(ascending=False)
        prec.index = [pretty(m) for m in prec.index]
        rep.append(f"\n5. PRECISION OF THE TOP-{a.top_k} EDGES (share in the reference network, mean over runs)\n" + "-" * 100)
        rep.append(prec.round(3).to_string() + "\n")
    if bio:
        rep.append("\n6. WELL-KNOWN REGULATORS (cell-type ChIP-seq): reference targets among each method's top-10 predicted targets\n"
                   + "-" * 100)
        rep += bio
    if entries:
        build_explorer(entries, os.path.join(out, "interactive_network_real.html"))

    # ---- 7. hybrid GNN (its own runs: lofgof has no GNN result, the tables above stay over all runs)
    gnn_m = _present(df, GNN)
    if gnn_m:
        # references scored on the GNN's own test pairs (gene-disjoint protocol); older GNN runs: all pairs
        same = _present(df, [f"{m}@gnn_pairs" for m in ("genie3", "scGPT_official_attn", "pearson", "tf_expression")])
        ref = same or _present(df, ["genie3", "scGPT_official_attn", "pearson"])
        g = df[df.method.isin(gnn_m)]
        k = int(g.gene_folds.max()) if "gene_folds" in g and g.gene_folds.notna().any() else 1
        rep.append("\n7. HYBRID GNN (released-model embeddings + classical priors; leave-one-data-set-out per network"
                   + (f", gene-disjoint with {k} folds)" if k > 1 else ")") + "\n" + "-" * 100)
        if "shared_pos_frac" in g and g.shared_pos_frac.notna().any():
            sh = g.drop_duplicates("dataset").shared_pos_frac
            rep.append(f"Reference edges of a held-out data set that are reference edges of another data set of the same "
                       f"network: mean {100 * sh.mean():.0f}% (min {100 * sh.min():.0f}%, max {100 * sh.max():.0f}%).")
        if k > 1:
            rep.append("No regulator or target scored in a held-out data set had a label in training (gene folds by human "
                       "symbol); only same-fold pairs are scored,\nand the references ([GNN test pairs]) are scored on "
                       "exactly these pairs.\n")
        else:
            rep.append("WARNING: no gene split - labels of the scored genes are shared with the training data sets "
                       "(same networks), so the GNN can memorise\ngene identities; compare only with the "
                       "untrained-embedding control.\n")
        T = S.summary_table(df, "auroc", gnn_m + ref, cluster=_data_set)
        n_gnn = len(S.score_matrix(df, "auroc", gnn_m + ref))
        T.to_csv(os.path.join(out, "hybrid_summary.csv"), index=False)
        rep.append(f"AUROC over the {n_gnn} runs with a GNN result:\n" + _table(T) + "\n")
        for metric in ("aupr_ratio", "epr", "auroc_pertf"):
            t = S.summary_table(df, metric, gnn_m + ref, cluster=_data_set)[["method", "mean", "ci_low", "ci_high"]]
            rep.append(f"{metric}:\n" + _table(t) + "\n")
        t = df[df.method.isin(gnn_m + ref)].pivot_table(index="method", columns="network", values="auroc", aggfunc="mean")
        t.index = [pretty(m) for m in t.index]
        rep.append("AUROC by network:\n" + t.round(3).to_string() + "\n")
        gp = [x for b in ["gnn_prior_only", "gnn_hybrid_randomemb", "gnn_fm_only"] + ref[:2]
              for x in [paired(df, "auroc", "gnn_hybrid", b)] if x]
        if gp:
            P = pd.DataFrame(gp)
            P["a"], P["b"] = [pretty(m) for m in P.a], [pretty(m) for m in P.b]
            rep.append("paired (AUROC; two-sided Wilcoxon; p_datasets over the data sets = the valid test, p_runs over the "
                       "runs):\n" + P.round(3).to_string(index=False) + "\n")

    with open(os.path.join(out, "REPORT_official.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print("\n".join(rep[:40]))
    print(f"\n{len(runs)} runs -> {out}: REPORT_official.txt, {len(made)} figures"
          + (", interactive_network_real.html" if entries else ""))


if __name__ == "__main__":
    main()
