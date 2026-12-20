"""Analysis stage: statistics, figures, interpretation, interactive explorer and the plain-text results report."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import figures as F
from . import interpret as I
from . import stats as S
from .interactive import build_explorer
from .naming import CLASSICAL, FM_PRIMARY, GROUP_COLORS, MAIN_METHODS, group, pretty

REGIMES = ["random", "scratch", "pretrained", "pretrained_ft"]
REGIME_LABEL = {"random": "random init (control)", "scratch": "from scratch", "pretrained": "pretrained (leave-replicate-out)",
                "pretrained_ft": "pretrained + fine-tuned"}


def _tab(df, floatfmt=3):
    return df.to_string(index=False, float_format=lambda x: f"{x:.{floatfmt}f}")


def _section(title):
    return f"\n{'=' * 100}\n{title}\n{'=' * 100}\n"


def stage_analysis(cfg, root):
    from ..pipeline import load_ds, load_registry, paths
    P = paths(cfg, root)
    R, FIG = P["results"], P["figs"]
    main = pd.read_csv(os.path.join(R, "metrics_main.csv"))
    main = main[main.group == "main"]
    rif = os.path.join(R, "metrics_random_init.csv")
    if os.path.exists(rif):          # chance level of the FM read-outs: mean over several random initialisations
        main = pd.concat([main[~main.method.str.contains("_random_")], pd.read_csv(rif)])
    out = []
    reg = load_registry(cfg, root)

    # ------------------------------------------------------------------ 1. headline comparison
    out.append(_section("1. HEADLINE COMPARISON  (main benchmark: %d data sets)" % main.dataset.nunique()))
    out.append("Methods: classical baselines vs. mini scGPT-/Geneformer-style foundation models (pretrained regime). "
               "AUROC and AUPR ratio (= AUPR / edge density; 1 = random) are averaged over data sets; 95% bootstrap CI over data sets.\n")
    res = {}
    for metric in ("auroc", "aupr_ratio", "epr"):
        T = S.summary_table(main, metric, MAIN_METHODS)
        T["method"] = T["method"].map(pretty)
        res[metric] = T
        out.append(f"--- {metric} ---\n" + _tab(T) + "\n")
    F.fig_summary(main, "auroc", MAIN_METHODS, os.path.join(FIG, "fig1_auroc_summary.png"), "AUROC by method", chance=0.5)
    F.fig_summary(main, "aupr_ratio", MAIN_METHODS, os.path.join(FIG, "fig2_aupr_ratio_summary.png"), "AUPR ratio by method", chance=1.0)
    F.fig_heatmap(main, "auroc", MAIN_METHODS, os.path.join(FIG, "fig3_heatmap_auroc.png"), "AUROC per data set", center=0.5)
    F.fig_heatmap(main, "aupr_ratio", MAIN_METHODS, os.path.join(FIG, "fig4_heatmap_aupr_ratio.png"), "AUPR ratio per data set")

    # robustness to node-level effects
    out.append("--- ROBUSTNESS: pooled metrics can be inflated by node-level effects (e.g. highly expressed TFs score high for every target). "
               "The within-TF AUROC ranks the targets of ONE TF at a time and averages over TFs. ---")
    Tp = S.summary_table(main, "auroc_pertf", MAIN_METHODS)
    Tp["method"] = Tp["method"].map(pretty)
    out.append("--- within-TF AUROC ---\n" + _tab(Tp) + "\n")
    F.fig_summary(main, "auroc_pertf", MAIN_METHODS, os.path.join(FIG, "fig2b_auroc_per_tf_summary.png"), "Within-TF AUROC by method", chance=0.5)
    triv = main[main.method.isin(["tf_expression", "target_expression"])]
    if len(triv):
        tt = triv.groupby("method")[["auroc", "auroc_pertf", "auroc_pertarget", "aupr_ratio"]].mean()
        tt.index = [pretty(m) for m in tt.index]
        out.append("--- Trivial node-level predictors (know nothing about pairs): pooled AUROC above 0.5 with ~0.5 within-TF AUROC "
                   "signals a node-level confound ---\n" + tt.round(3).to_string() + "\n")
        tk = triv.groupby(["method", "kind"])[["auroc", "auroc_pertf", "aupr_ratio"]].mean().round(3)
        tk.index = [(pretty(a), b) for a, b in tk.index]
        out.append("by data-set kind (note SERGIO: in DS1 highly expressed TFs are the hubs, and highly expressed genes are the targets, so "
                   "pooled AUROC/AUPR of ANY method that tracks expression level is inflated):\n" + tk.to_string() + "\n")

    # sensitivity: BoolODE data sets only (SERGIO DS1 has strong node-level expression confounds, see below)
    bo = main[main.kind != "sergio"]
    out.append("--- SENSITIVITY: the %d BoolODE data sets only (without SERGIO DS1) ---" % bo.dataset.nunique())
    for metric in ("auroc", "auroc_pertf", "aupr_ratio"):
        Tb = S.summary_table(bo, metric, MAIN_METHODS)
        Tb["method"] = Tb["method"].map(pretty)
        out.append(f"{metric}:\n" + _tab(Tb) + "\n")
    # by data-set kind
    kinds = []
    for kind, d in main.groupby("kind"):
        M = S.score_matrix(d, "auroc", MAIN_METHODS)
        kinds.append(M.mean().rename(kind))
    kt = pd.concat(kinds, axis=1)
    kt.index = [pretty(m) for m in kt.index]
    out.append("--- mean AUROC by data-set kind ---\n" + kt.round(3).to_string() + "\n")
    kt.to_csv(os.path.join(R, "auroc_by_kind.csv"))

    # ------------------------------------------------------------------ 2. statistics
    out.append(_section("2. STATISTICAL COMPARISON"))
    for metric in ("auroc", "aupr_ratio"):
        M = S.score_matrix(main, metric, MAIN_METHODS)
        fr = S.friedman(M)
        cd = S.nemenyi_cd(M.shape[0], M.shape[1])
        ranks = S.average_ranks(M)
        out.append(f"--- {metric}: Friedman chi2 = {fr['statistic']:.2f}, p = {fr['p']:.3g} (Iman-Davenport p = {fr['p_iman_davenport']:.3g}); "
                   f"n = {fr['n']} data sets, k = {fr['k']} methods; Nemenyi CD (alpha 0.05) = {cd:.2f}")
        out.append("average ranks (1 = best): " + ", ".join(f"{pretty(m)} {r:.2f}" for m, r in ranks.items()) + "\n")
        F.fig_cd(main, metric, MAIN_METHODS, os.path.join(FIG, f"fig5_cd_{metric}.png"), f"Critical-difference diagram ({metric})")
        W = S.pairwise_wilcoxon(M)
        W.to_csv(os.path.join(R, f"pairwise_wilcoxon_{metric}.csv"), index=False)
        sig = W[W.significant].copy()
        sig["a"], sig["b"] = sig.a.map(pretty), sig.b.map(pretty)
        out.append(f"significant pairwise differences (Wilcoxon signed-rank, Holm-adjusted p < 0.05): {len(sig)} of {len(W)} pairs\n"
                   + (_tab(sig[['a', 'b', 'mean_diff', 'wins', 'ties', 'losses', 'effect_r', 'p_holm']]) if len(sig) else "  none") + "\n")
    vr = S.vs_random(main, "auroc")
    vr["method"] = vr["method"].map(pretty)
    out.append("--- Is each method better than chance? (one-sided Wilcoxon of AUROC minus random baseline, Holm) ---\n" + _tab(vr) + "\n")
    vr.to_csv(os.path.join(R, "vs_random_auroc.csv"), index=False)

    # FM vs best classical, paired
    M = S.score_matrix(main, "auroc", MAIN_METHODS)
    best_cl = M[CLASSICAL].mean().idxmax()
    ref = S.pairwise_wilcoxon(M[[best_cl] + FM_PRIMARY], reference=best_cl)
    ref["a"], ref["b"] = ref.a.map(pretty), ref.b.map(pretty)
    out.append(f"--- Foundation-model read-outs vs. the best classical method on average ({pretty(best_cl)}), AUROC, paired over data sets ---\n"
               + _tab(ref[['a', 'b', 'mean_diff', 'wins', 'ties', 'losses', 'effect_r', 'p', 'p_holm']]) + "\n(mean_diff > 0: classical better)\n")
    bo = S.best_of_group(M, {"best classical": CLASSICAL, "best FM read-out": FM_PRIMARY})
    out.append(f"--- Oracle upper bound (best member of each group chosen per data set WITH the labels): classical {bo['best classical'].mean():.3f} vs FM {bo['best FM read-out'].mean():.3f} mean AUROC ---\n")

    # ------------------------------------------------------------------ 3. what matters inside the FMs
    out.append(_section("3. WHAT DO THE FOUNDATION-MODEL READ-OUTS DEPEND ON?"))
    rows, cols = [], [(REGIME_LABEL[r], c) for r, c in zip(REGIMES, ["#8a8985", "#9ec5f4", "#2a78d6", "#104281"])]
    reg_tab = {}
    for fm in ("scGPT", "Geneformer"):
        for read in ("attn", "pert"):
            names = [f"{fm}_{r}_{read}" for r in REGIMES]
            rows.append((f"{fm}-mini\n{'attention' if read == 'attn' else 'perturbation'}", names))
            M = S.score_matrix(main, "auroc", names)
            reg_tab[f"{fm} {read}"] = M.mean().rename(lambda m: m.split("_")[1] + ("_ft" if m.endswith("ft_attn") or m.endswith("ft_pert") else ""))
    F.fig_grouped(main, "auroc", rows, cols, os.path.join(FIG, "fig6_training_regimes.png"),
                  "Effect of training regime on read-out quality (AUROC)", chance=0.5)
    regdf = pd.DataFrame({k: pd.Series({REGIME_LABEL[r]: S.score_matrix(main, 'auroc', [f"{k.split()[0]}_{r}_{k.split()[1]}"]).iloc[:, 0].mean()
                                       for r in REGIMES}) for k in ("scGPT attn", "scGPT pert", "Geneformer attn", "Geneformer pert")})
    out.append("mean AUROC by training regime (random init = negative control; every read-out should beat it to claim learned regulation)\n" + regdf.round(3).to_string() + "\n")
    regdf.to_csv(os.path.join(R, "auroc_by_regime.csv"))
    for fm in ("scGPT", "Geneformer"):
        for read in ("attn", "pert"):
            M = S.score_matrix(main, "auroc", [f"{fm}_{r}_{read}" for r in REGIMES])
            for a, b in (("pretrained", "random"), ("scratch", "random"), ("pretrained", "scratch"), ("pretrained_ft", "pretrained")):
                A_, B_ = f"{fm}_{a}_{read}", f"{fm}_{b}_{read}"
                if A_ in M and B_ in M:
                    d = (M[A_] - M[B_])
                    p = S.stats.wilcoxon(M[A_], M[B_])[1] if (d != 0).sum() >= 6 else np.nan
                    out.append(f"  {fm} {read}: {a} vs {b}: mean diff {d.mean():+.3f} (wins {int((d > 0).sum())}/{len(d)}), Wilcoxon p = {p:.3g}")
    # attention read-out variants
    var = pd.read_csv(os.path.join(R, "metrics_main.csv"))
    var = var[(var.group == "main") & var.method.str.contains("pretrained")]
    vt = []
    for fm in ("scGPT", "Geneformer"):
        for v in ["attn", "attn@last", "attn@k2q", "attn@sym", "attn@masked"]:
            m = f"{fm}_pretrained_{v}"
            x = var[var.method == m]
            if len(x):
                vt.append(dict(model=fm + "-mini", readout=v, auroc=x.auroc.mean(), aupr_ratio=x.aupr_ratio.mean(), n=len(x)))
    if vt:
        vt = pd.DataFrame(vt)
        out.append("\n--- attention read-out variants (pretrained models; 'attn' = target query -> TF key, mean over layers/heads = primary read-out, fixed in advance) ---\n" + _tab(vt) + "\n")
        vt.to_csv(os.path.join(R, "attention_variants.csv"), index=False)

    # ------------------------------------------------------------------ 3b. data-matched controls
    cf = os.path.join(R, "metrics_controls.csv")
    if os.path.exists(cf):
        ctl = pd.read_csv(cf)
        ctl = ctl[ctl.group == "main"]
        both = pd.concat([main, ctl])
        both["primary"] = True
        cm = ["random", "pearson", "pearson_pooled", "genie3", "genie3_pooled", "scGPT_scratch_attn", "scGPT_pretrained_attn",
              "scGPT_scratch_pert", "scGPT_pretrained_pert", "Geneformer_pretrained_attn", "Geneformer_pretrained_pert"]
        out.append("\n--- DATA-MATCHED CONTROL: the pretrained models have 'seen' ~1,200 cells of OTHER replicates of the same network.  "
                   "'[data-matched control]' rows run the classical method on exactly those cells, i.e. with the same information. ---")
        for metric in ("auroc", "aupr_ratio"):
            Tc = S.summary_table(both, metric, cm)
            Tc["method"] = Tc["method"].map(pretty)
            out.append(f"{metric}:\n" + _tab(Tc) + "\n")
        Mc = S.score_matrix(both, "auroc", cm)
        for a_, b_ in (("scGPT_pretrained_pert", "genie3_pooled"), ("scGPT_pretrained_attn", "genie3_pooled"), ("scGPT_pretrained_pert", "genie3"),
                       ("scGPT_pretrained_attn", "genie3"), ("scGPT_pretrained_pert", "scGPT_scratch_pert"), ("scGPT_pretrained_attn", "scGPT_scratch_attn")):
            if a_ in Mc and b_ in Mc:
                d = Mc[a_] - Mc[b_]
                p = S.stats.wilcoxon(Mc[a_], Mc[b_])[1] if (d != 0).sum() >= 6 else np.nan
                out.append(f"  {pretty(a_)} minus {pretty(b_)}: mean AUROC diff {d.mean():+.3f}, wins {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {p:.3g} (uncorrected)")
        F.fig_summary(both, "auroc", cm, os.path.join(FIG, "fig6b_data_matched_controls.png"), "Pretrained models vs. data-matched classical controls (AUROC)", chance=0.5)

    # ------------------------------------------------------------------ 4. sweeps
    sweep_f = os.path.join(R, "metrics_sweep.csv")
    if os.path.exists(sweep_f):
        out.append(_section("4. UNDER WHICH CONDITIONS DO FOUNDATION MODELS HELP OR HURT?  (data size and dropout sweeps)"))
        sw = pd.read_csv(sweep_f)
        base = pd.read_csv(os.path.join(R, "metrics_main.csv"))
        base = base[(base.group == "main") & base.family.isin(cfg["sweep"]["families"]) & (base.rep < cfg["sweep"]["replicates"])]
        allm = pd.concat([sw, base])
        allm = allm.merge(reg[["name", "cells", "genes"]].rename(columns={"name": "dataset"}), on="dataset", how="left")
        drop = {r["name"]: 0.0 for _, r in reg.iterrows()}
        for dsn in allm.dataset.unique():
            drop[dsn] = float(dsn.split("_d")[-1]) / 100 if "_d" in dsn else 0.0
        allm["dropout"] = allm.dataset.map(drop)
        allm["n_cells"] = allm["cells"]
        mlist = ["pearson", "genie3", "grnboost2", "scGPT_pretrained_attn", "scGPT_scratch_attn", "scGPT_pretrained_pert",
                 "Geneformer_pretrained_attn", "Geneformer_pretrained_pert", "random"]
        cells_df = allm[(allm.dropout == 0) & allm.method.isin(mlist)]
        drop_df = allm[(allm.n_cells == cfg["data"]["n_cells"]) & allm.method.isin(mlist)]
        F.fig_sweep(cells_df, "auroc", mlist, "n_cells", os.path.join(FIG, "fig7_sweep_cells.png"), "AUROC vs. number of cells", "number of cells", xlog=True)
        F.fig_sweep(drop_df, "auroc", mlist, "dropout", os.path.join(FIG, "fig8_sweep_dropout.png"), "AUROC vs. dropout level", "dropout (BEELINE quantile cut-off = zeroing probability)")
        for name, d, col in (("number of cells", cells_df, "n_cells"), ("dropout", drop_df, "dropout")):
            t = d.pivot_table(index="method", columns=col, values="auroc", aggfunc="mean")
            t.index = [pretty(m) for m in t.index]
            out.append(f"mean AUROC vs {name} (families {cfg['sweep']['families']}, {cfg['sweep']['replicates']} replicates)\n" + t.round(3).to_string() + "\n")
            t.to_csv(os.path.join(R, f"sweep_{col}.csv"))

    # ------------------------------------------------------------------ 5. hybrid
    hyb_f = os.path.join(R, "metrics_hybrid.csv")
    if os.path.exists(hyb_f):
        out.append(_section("5. HYBRID GNN (foundation-model embeddings + classical priors)"))
        hy = pd.read_csv(hyb_f)
        hy["primary"] = True
        both = pd.concat([main[main.method.isin(["genie3", "grnboost2", "pearson", "scGPT_pretrained_attn", "Geneformer_pretrained_attn", "random"])], hy])
        hm = ["random", "pearson", "genie3", "scGPT_pretrained_attn", "gnn_prior_only", "gnn_fm_only", "gnn_gnn_graph_only", "gnn_hybrid", "gnn_hybrid_randomemb"]
        Th = S.summary_table(both, "auroc", [m for m in hm if m in set(both.method)])
        Th2 = S.summary_table(both, "aupr_ratio", [m for m in hm if m in set(both.method)])
        for T_, nm in ((Th, "auroc"), (Th2, "aupr_ratio")):
            T_["method"] = T_["method"].map(pretty)
            out.append(f"--- {nm}: hybrid models are trained on the OTHER network families (same pretraining fold) and applied to the held-out family; unsupervised methods on the same pairs ---\n" + _tab(T_) + "\n")
        M = S.score_matrix(both, "auroc", [m for m in hm if m in set(both.method)])
        W = S.pairwise_wilcoxon(M[[c for c in ["gnn_hybrid", "gnn_prior_only", "gnn_hybrid_randomemb", "genie3"] if c in M]], reference="gnn_hybrid")
        W["a"], W["b"] = W.a.map(pretty), W.b.map(pretty)
        out.append("--- Does the FM embedding add information? hybrid vs ablations (AUROC, Wilcoxon, Holm) ---\n" + _tab(W[['a', 'b', 'mean_diff', 'wins', 'ties', 'losses', 'p', 'p_holm']]) + "\n")
        F.fig_summary(both, "auroc", [m for m in hm if m in set(both.method)], os.path.join(FIG, "fig9_hybrid_auroc.png"), "Hybrid GNN and ablations (AUROC)", chance=0.5)
        F.fig_summary(both, "aupr_ratio", [m for m in hm if m in set(both.method)], os.path.join(FIG, "fig10_hybrid_aupr.png"), "Hybrid GNN and ablations (AUPR ratio)", chance=1.0)

    # ------------------------------------------------------------------ 6. interpretation
    out.append(_section("6. BIOLOGICAL / TOPOLOGICAL INTERPRETATION"))
    interp_methods = ["pearson", "genie3", "grnboost2", "scGPT_pretrained_attn", "scGPT_pretrained_pert", "Geneformer_pretrained_attn",
                      "Geneformer_pretrained_pert", "random"]
    tax_rows, motif_rows, hub_rows = {m: [] for m in interp_methods}, [], {m: [] for m in interp_methods}
    entries, notes = [], []
    names = reg[reg.group == "main"]["name"].tolist()
    hy_scores = {}
    for name in names:
        ds = load_ds(name, cfg, root)
        z = np.load(os.path.join(P["scores"], f"{name}.npz"))
        scores = {k[2:]: z[k] for k in z.files if k.startswith("S|")}
        hf = os.path.join(P["scores"], f"{name}_hybrid.npz")
        if os.path.exists(hf):
            zh = np.load(hf)
            scores.update({f"gnn_{k}": zh[k] for k in zh.files})
        rng = np.random.default_rng(0)
        scores["random"] = rng.random(scores["pearson"].shape)
        for m in interp_methods:
            if m in scores:
                tax_rows[m].append(I.error_taxonomy(ds, scores[m]))
                hub_rows[m].append(I.hub_agreement(ds, scores[m]))
                mt = I.motif_recall(ds, scores[m])
                mt["method"], mt["dataset"] = m, name
                motif_rows.append(mt)
        if ds.family in cfg["data"]["curated"] and ds.meta.get("rep", 0) == 0:
            notes.append(f"\n[{ds.family}] ({ds.n_genes} genes, {int(ds.truth_matrix().sum())} true edges)")
            notes += I.biological_notes(ds, scores, [m for m in ("pearson", "genie3", "scGPT_pretrained_attn", "Geneformer_pretrained_attn") if m in scores])
        want_viz = (ds.family in cfg["data"]["curated"] or ds.family in ("LI", "BF", "BFC", "CY", "TF", "LL") or ds.family == "DS1") and ds.meta.get("rep", 0) == 0
        if want_viz:
            from ..evaluation.metrics import edge_metrics
            vm = [m for m in MAIN_METHODS if m in scores and m != "random"] + [m for m in scores if m.startswith("gnn_hybrid") or m == "gnn_prior_only"]
            mask = ds.candidate_mask()
            truth = ds.truth_matrix()
            em = {m: edge_metrics(scores[m], truth, mask) for m in vm}
            entries.append(dict(name=ds.name, genes=ds.genes, tfs=ds.tfs, mask=mask,
                                truth=[[a, b, t] for a, b, t in ds.truth[["Gene1", "Gene2", "Type"]].itertuples(index=False) if a != b],
                                scores={m: scores[m] for m in vm}, auroc={m: em[m]["auroc"] for m in vm}, aupr_ratio={m: em[m]["aupr_ratio"] for m in vm}))
    tax = pd.DataFrame({m: pd.DataFrame(v).mean() for m, v in tax_rows.items() if v}).T
    tax.to_csv(os.path.join(R, "error_taxonomy.csv"))
    F.fig_taxonomy(tax, os.path.join(FIG, "fig11_error_taxonomy.png"), "What do the top-k predicted edges look like?")
    t2 = tax.copy()
    t2.index = [pretty(m) for m in t2.index]
    out.append("Error taxonomy of the top-k predictions (k = #true edges), mean share over data sets:\n" + (t2 * 100).round(1).to_string() + "\n")
    mt = pd.concat(motif_rows)
    mt.to_csv(os.path.join(R, "motif_recall.csv"), index=False)
    for col, nm in (("sign_class", "edge sign"), ("in_feedback_loop", "lies on a feedback loop"), ("from_hub", "regulator is a hub (high out-degree)")):
        tt = mt.groupby(["method", col]).recovered.mean().unstack()
        tt.index = [pretty(m) for m in tt.index]
        out.append(f"Recall of true edges in the top-k by {nm}:\n" + (tt * 100).round(1).to_string() + "\n")
    hub = pd.Series({pretty(m): np.nanmean(v) for m, v in hub_rows.items() if v}, name="spearman(pred. vs true out-degree)")
    out.append("Do methods recover which TFs are hubs?  mean Spearman correlation of predicted vs true regulator out-degree:\n" + hub.round(3).to_string() + "\n")
    out.append("Mutual-inhibition switches in the curated networks (percentile rank among all candidate pairs; 1.0 = top-ranked):")
    out += notes if notes else ["  (no curated data sets in this run)"]
    if entries:
        build_explorer(entries, os.path.join(R, "interactive_network.html"))
        out.append(f"\nInteractive network explorer: results/interactive_network.html ({len(entries)} data sets)")

    # ------------------------------------------------------------------ 7. scalability case study
    lf = os.path.join(R, "metrics_large.csv")
    if os.path.exists(lf):
        out.append(_section("7. SCALABILITY CASE STUDY (SERGIO DS2, 400 genes, reduced training budget, from-scratch FM models)"))
        lg = pd.read_csv(lf)
        lt = lg[lg.primary].groupby("method")[["auroc", "aupr", "aupr_ratio", "epr"]].mean().sort_values("auroc", ascending=False)
        lt.index = [pretty(m) for m in lt.index]
        out.append(lt.round(3).to_string() + "\n")

    # ------------------------------------------------------------------ write
    txt = "\n".join(out)
    with open(os.path.join(R, "RESULTS.txt"), "w", encoding="utf-8") as fh:
        fh.write("GRN FOUNDATION-MODEL BENCHMARK -- AUTOMATICALLY GENERATED RESULTS\n"
                 "(foundation models = MINI scGPT-/Geneformer-style transformers trained here; see README.txt for the scope of this claim)\n")
        fh.write(txt)
    return txt
