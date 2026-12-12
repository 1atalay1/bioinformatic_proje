"""Demo web app of the project: results of the released models, network explorer, hybrid GNN, simulation, live run.

Start it from the repository root:

    pip install -r requirements.txt
    streamlit run app/demo_app.py

Everything except the "Live run" page reads the result files shipped in the repository (results_official/, results/);
the live run trains a small scGPT-style model on a simulated data set on the CPU (about 1-2 minutes).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.stats import wilcoxon

APP = Path(__file__).resolve().parent
ROOT = APP.parent
for p in (ROOT, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from grnfm.analysis.naming import pretty as _pretty  # noqa: E402

GNN_NAMES = {"gnn_hybrid": "Hybrid GNN (embeddings + prior graph + classical scores)",
             "gnn_gnn_graph_only": "GNN: embeddings + prior graph",
             "gnn_fm_only": "GNN: embeddings only",
             "gnn_prior_only": "GNN: classical scores only",
             "gnn_hybrid_randomemb": "Hybrid GNN with untrained-model embeddings"}


def pretty(method: str) -> str:
    return GNN_NAMES.get(method) or _pretty(method)

REAL = ROOT / "results_official" / "analysis"
SIM = ROOT / "results"

ACCENT, WARM, SLATE, LIGHT, INK = "#2A5FC4", "#B8561A", "#5B6B82", "#B8C0CC", "#13233A"
KIND_COLORS = {"released model": ACCENT, "trained mini model": ACCENT, "hybrid GNN": "#6250D6", "classical": SLATE,
               "untrained copy": WARM, "null / random": LIGHT}
METRICS = {  # label -> (column, summary file, chance level)
    "AUROC": ("auroc", "summary_auroc.csv", 0.5),
    "AUPR ratio": ("aupr_ratio", "summary_aupr_ratio.csv", 1.0),
    "Early precision ratio (EPR)": ("epr", "summary_epr.csv", 1.0),
    "Within-TF AUROC": ("auroc_pertf", "summary_auroc_pertf.csv", 0.5),
}
MAIN_REAL = ["scGPT_official_attn", "scGPT_official_pert", "Geneformer_official_attn", "Geneformer_official_pert",
             "scGPT_official_randinit_attn", "scGPT_official_randinit_pert", "Geneformer_official_randinit_attn",
             "Geneformer_official_randinit_pert", "pearson", "spearman", "mutual_info", "genie3", "grnboost2",
             "tf_expression", "target_expression", "random"]

st.set_page_config(page_title="GRNs from single-cell foundation models", page_icon="🧬", layout="wide")


# ----------------------------------------------------------------------------------------------- helpers
def kind_of(method: str) -> str:
    if method == "gnn_hybrid_randomemb":
        return "untrained copy"
    if method.startswith("gnn"):
        return "hybrid GNN"
    if "randinit" in method or "_random_" in method:
        return "untrained copy"
    if method.startswith(("scGPT_official", "Geneformer_official")):
        return "released model"
    if method.startswith(("scGPT", "Geneformer")):
        return "trained mini model"
    if method in ("tf_expression", "target_expression", "random") or method.startswith("tf_expression"):
        return "null / random"
    return "classical"


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def real_metrics() -> pd.DataFrame:
    m = load_csv(str(REAL / "metrics_official_all.csv"))
    m["name"] = m["method"].map(pretty)
    return m


def by_data_set(m: pd.DataFrame, col: str) -> pd.DataFrame:
    """Mean over the networks of each data set: the unit of every test (7 data sets)."""
    return m.groupby(["family", "method"])[col].mean().unstack("method")


def paired(dsm: pd.DataFrame, a: str, b: str) -> dict:
    d = (dsm[a] - dsm[b]).dropna()
    p = wilcoxon(d).pvalue if len(d) and (d != 0).any() else float("nan")
    return {"A": pretty(a), "B": pretty(b), "mean A": dsm[a].mean(), "mean B": dsm[b].mean(),
            "difference": d.mean(), "data sets won": f"{int((d > 0).sum())} of {len(d)}", "p (Wilcoxon)": p}


def dot_ci_chart(df: pd.DataFrame, chance: float, title: str, highlight: str | None = None) -> alt.Chart:
    """Mean with 95% CI per method, sorted, coloured by kind of method."""
    df = df.copy()
    df["kind"] = df["method"].map(kind_of)
    df["name"] = df["method"].map(pretty)
    df["focus"] = df["method"] == highlight
    order = df.sort_values("mean", ascending=False)["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False))
    kinds = [k for k in KIND_COLORS if k in set(df["kind"])]
    color = alt.Color("kind:N", scale=alt.Scale(domain=kinds, range=[KIND_COLORS[k] for k in kinds]),
                      legend=alt.Legend(title=None, orient="top", columns=3))
    rule = alt.Chart(df).mark_rule(strokeWidth=2).encode(y=y, x=alt.X("ci_low:Q", title=title,
                                                                         scale=alt.Scale(zero=False)),
                                                         x2="ci_high:Q", color=color)
    pts = alt.Chart(df).mark_circle(opacity=1).encode(
        y=y, x="mean:Q", color=color, size=alt.condition("datum.focus", alt.value(220), alt.value(110)),
        tooltip=["name", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("ci_low:Q", format=".3f"),
                 alt.Tooltip("ci_high:Q", format=".3f")])
    ref = alt.Chart(pd.DataFrame({"x": [chance]})).mark_rule(strokeDash=[4, 4], color="#8A8985").encode(
        x=alt.X("x:Q", title=title))
    return (ref + rule + pts).properties(height=100 + 32 * len(df))


def draw_network(edges: pd.DataFrame, title: str):
    """Regulators on the left, targets on the right; reference edges solid blue, others dashed grey."""
    regs = list(dict.fromkeys(edges["regulator"]))
    tgts = list(dict.fromkeys(edges["target"]))
    n = max(len(regs), len(tgts), 2)
    pos = {("R", r): (0.0, 1 - i / max(len(regs) - 1, 1)) for i, r in enumerate(regs)}
    pos.update({("T", t): (1.0, 1 - i / max(len(tgts) - 1, 1)) for i, t in enumerate(tgts)})
    fig, ax = plt.subplots(figsize=(7, 0.32 * n + 1.2))
    for _, e in edges.iterrows():
        (x0, y0), (x1, y1) = pos[("R", e.regulator)], pos[("T", e.target)]
        ax.plot([x0, x1], [y0, y1], color=ACCENT if e.in_reference else "#A7AFBA",
                ls="-" if e.in_reference else (0, (4, 3)), lw=2.0 if e.in_reference else 1.2, zorder=1)
    for r in regs:
        x, y = pos[("R", r)]
        ax.scatter([x], [y], s=160, marker="s", color=INK, zorder=2)
        ax.text(x - 0.04, y, r, ha="right", va="center", fontsize=9)
    for t in tgts:
        x, y = pos[("T", t)]
        ax.scatter([x], [y], s=90, color="#DCE6F7", edgecolor=INK, zorder=2)
        ax.text(x + 0.04, y, t, ha="left", va="center", fontsize=9)
    ax.plot([], [], color=ACCENT, lw=2, label="in the reference network")
    ax.plot([], [], color="#A7AFBA", lw=1.2, ls=(0, (4, 3)), label="not in the reference")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02 + 0.6 / n), ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=24)
    fig.tight_layout()
    return fig


@st.cache_data
def known_regulators() -> pd.DataFrame:
    """Section 6 of REPORT_official.txt: reference targets among each method's top 10 for well-known TFs."""
    text = (REAL / "REPORT_official.txt").read_text(encoding="utf-8")
    sec = text.split("6. WELL-KNOWN REGULATORS", 1)[-1].split("\n7. ", 1)[0]
    rows, run = [], None
    for line in sec.splitlines():
        if line.startswith("["):
            run = line.strip("[]")
        m = re.match(r"\s+(\S+) \((\d+) reference targets in the panel\): (.*)", line)
        if m and run:
            row = {"run": run, "TF": m.group(1), "reference targets in panel": int(m.group(2))}
            for part in m.group(3).split(" | "):
                meth, hits = part.rsplit(": ", 1)
                row[meth] = hits
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- pages
def page_overview():
    st.title("Do scGPT and Geneformer learn gene regulation?")
    st.caption("CENG461 Bioinformatics term project · Osman Gazi Atalay, Emir, Bilge")
    st.markdown(
        "A **gene regulatory network** (GRN) says which transcription factor (TF) controls which gene. "
        "We asked whether two single-cell foundation models, **scGPT** and **Geneformer**, learned such regulation "
        "in pretraining, and whether it can be read out of the released weights without any training: from their "
        "**attention** and from **in-silico perturbation**. Every read-out is compared with an **untrained copy** of the "
        "same model, five **classical methods** and **null predictors**, on 7 real BEELINE data sets (22 runs).")
    s = load_csv(str(REAL / "summary_auroc.csv")).set_index("method")["mean"]
    c = st.columns(4)
    c[0].metric("scGPT attention, released", f"{s['scGPT_official_attn']:.3f}",
                f"{s['scGPT_official_attn'] - s['scGPT_official_randinit_attn']:+.3f} vs untrained copy")
    c[1].metric("GENIE3, best classical", f"{s['genie3']:.3f}")
    c[2].metric("scGPT attention, untrained copy", f"{s['scGPT_official_randinit_attn']:.3f}")
    c[3].metric("Geneformer attention, released", f"{s['Geneformer_official_attn']:.3f}",
                f"{s['Geneformer_official_attn'] - s['Geneformer_official_randinit_attn']:+.3f} vs untrained copy")
    st.caption("Mean AUROC over 22 runs; chance = 0.5.")
    st.subheader("What each page shows")
    st.markdown(
        "- **Real-data results**: every method and metric, by data set, released versus untrained, by reference network.\n"
        "- **Network explorer**: the top predicted edges of each method and which of them are in the reference.\n"
        "- **Hybrid GNN**: a graph neural network on the models' gene embeddings, with gene-disjoint evaluation.\n"
        "- **Simulation (Part B)**: small models on 33 simulated data sets with a known network.\n"
        "- **Live run**: trains a small scGPT on a simulated data set now and scores it against GENIE3 and its untrained copy.")
    st.subheader("Main findings")
    st.markdown(
        "1. Released **scGPT** attention beats its untrained copy and GENIE3 on **7 of 7** data sets (p = 0.016).\n"
        "2. The signal is strongest against **STRING** (co-function), near chance on cell-type ChIP-seq (binding).\n"
        "3. Released **Geneformer V1-10M** does not beat its untrained copy with either read-out.\n"
        "4. GENIE3 keeps a slightly better top of the list (early precision 2.83 versus 2.62, not significant).")


def page_real():
    st.header("Real data: released models versus controls")
    label = st.selectbox("Metric", list(METRICS))
    col, fname, chance = METRICS[label]
    summ = load_csv(str(REAL / fname))
    st.subheader(f"Mean {label} of all 16 methods (95% CI, data sets resampled)")
    st.altair_chart(dot_ci_chart(summ, chance, label, "scGPT_official_attn"), use_container_width=True)

    m = real_metrics()
    m = m[m.method.isin(MAIN_REAL)]
    dsm = by_data_set(m, col)
    st.subheader("Released weights versus untrained copies and GENIE3")
    pairs = [("scGPT_official_attn", "scGPT_official_randinit_attn"), ("scGPT_official_pert", "scGPT_official_randinit_pert"),
             ("Geneformer_official_attn", "Geneformer_official_randinit_attn"),
             ("Geneformer_official_pert", "Geneformer_official_randinit_pert"),
             ("scGPT_official_attn", "genie3"), ("scGPT_official_pert", "genie3")]
    rvc = load_csv(str(REAL / "released_vs_controls.csv"))
    rvc = rvc[rvc.metric == col].set_index(["a", "b"])
    rows = []
    for a, b in pairs:
        if (a, b) in rvc.index:
            r = rvc.loc[(a, b)]
            rows.append({"A": pretty(a), "B": pretty(b), "mean A": r.mean_a, "mean B": r.mean_b,
                         "difference": r.mean_a - r.mean_b, "data sets won": f"{int(r.ds_wins)} of {int(r.datasets)}",
                         "p (Wilcoxon)": r.p_datasets})
        else:
            rows.append(paired(dsm, a, b))
    tab = pd.DataFrame(rows)
    st.dataframe(tab.style.format({"mean A": "{:.3f}", "mean B": "{:.3f}", "difference": "{:+.3f}",
                                   "p (Wilcoxon)": "{:.3f}"}), hide_index=True, use_container_width=True)
    st.caption("Means over the 22 runs. Wins and the two-sided paired Wilcoxon test are over the 7 data sets "
               "(each data set's networks averaged first); 0.016 is the smallest p possible with 7 data sets.")

    st.subheader(f"{label} per data set")
    heat = dsm.reset_index().melt(id_vars="family", var_name="method", value_name="value")
    heat["name"] = heat["method"].map(pretty)
    order = summ.sort_values("mean", ascending=False)["method"].map(pretty).tolist()
    base = alt.Chart(heat).encode(x=alt.X("family:N", title=None), y=alt.Y("name:N", sort=order, title=None,
                                                                         axis=alt.Axis(labelLimit=360, labelOverlap=False)))
    rect = base.mark_rect().encode(color=alt.Color("value:Q", scale=alt.Scale(scheme="blues"), title=label))
    txt = base.mark_text(fontSize=11).encode(text=alt.Text("value:Q", format=".3f"),
                                             color=alt.condition(f"datum.value > {heat.value.quantile(0.75)}",
                                                                 alt.value("white"), alt.value(INK)))
    st.altair_chart((rect + txt).properties(height=26 * heat.name.nunique()), use_container_width=True)

    st.subheader(f"{label} by reference network")
    default = ["scGPT_official_attn", "genie3", "scGPT_official_randinit_attn", "Geneformer_official_attn"]
    pick = st.multiselect("Methods", MAIN_REAL, default=default, format_func=pretty)
    net = m[m.method.isin(pick)].groupby(["network", "method"])[col].mean().reset_index()
    net["name"] = net["method"].map(pretty)
    bars = alt.Chart(net).mark_bar().encode(
        x=alt.X("network:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=300)), xOffset="name:N",
        y=alt.Y(f"{col}:Q", title=label, scale=alt.Scale(zero=False)),
        color=alt.Color("name:N", title=None, legend=alt.Legend(orient="top", columns=2, labelLimit=400)),
        tooltip=["network", "name", alt.Tooltip(f"{col}:Q", format=".3f")])
    st.altair_chart(bars.properties(height=360), use_container_width=True)


def page_explorer():
    st.header("Network explorer")
    te = load_csv(str(REAL / "top_edges.csv"))
    c = st.columns([2, 2, 1])
    run = c[0].selectbox("Run (data set and reference network)", sorted(te.dataset.unique()),
                         index=sorted(te.dataset.unique()).index("hHep_ChIP-seq_500"))
    meths = sorted(te[te.dataset == run].method.unique(), key=lambda x: (kind_of(x), x))
    method = c[1].selectbox("Method", meths, format_func=pretty,
                            index=meths.index("scGPT_official_attn") if "scGPT_official_attn" in meths else 0)
    k = c[2].slider("Top edges", 5, int(te.groupby(["dataset", "method"]).size().min()), 20)
    sub = te[(te.dataset == run) & (te.method == method)].nsmallest(k, "rank")
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(draw_network(sub, f"{pretty(method)} · {run}"))
    with right:
        st.metric(f"Precision of the top {k}", f"{sub.in_reference.mean():.0%}",
                  f"{int(sub.in_reference.sum())} of {k} edges in the reference")
        st.dataframe(sub[["rank", "regulator", "target", "score", "in_reference"]], hide_index=True,
                     use_container_width=True, height=420)

    st.subheader("Well-known regulators: reference targets among each method's top 10")
    kr = known_regulators()
    st.dataframe(kr, hide_index=True, use_container_width=True)
    st.caption("Cell-type ChIP-seq networks. HNF4A and FOXA1 are hepatocyte master regulators (hHep), "
               "NANOG, POU5F1 and SOX2 pluripotency factors (hESC).")

    with st.expander("Full interactive explorer (every run and method)"):
        components.html((REAL / "interactive_network_real.html").read_text(encoding="utf-8"), height=900,
                        scrolling=True)


def page_gnn():
    st.header("Hybrid GNN: gene embeddings + graph + classical scores")
    st.info(
        "**Why gene-disjoint folds.** Our first protocol held out one data set at a time. But STRING and non-specific "
        "ChIP-seq are one network per species and the three mHSC data sets share one ChIP-seq network, so 41% of a "
        "held-out data set's reference edges were also training labels. The GNN memorised hub genes: AUROC 0.734, "
        "and still 0.711 with embeddings from untrained models. Now genes are split into 3 folds by human symbol, so "
        "no scored gene was labelled in training, and the reference methods are scored on exactly the same pairs.")
    hs = load_csv(str(REAL / "hybrid_summary.csv"))
    st.altair_chart(dot_ci_chart(hs, 0.5, "AUROC on the held-out pairs", "gnn_hybrid"), use_container_width=True)
    m = real_metrics()
    g = m[m.method.str.startswith("gnn") | m.method.str.contains("@gnn_pairs")]
    for col, lab in (("auroc", "AUROC"), ("auroc_pertarget", "within-target AUROC")):
        dsm = by_data_set(g, col)
        tab = pd.DataFrame([paired(dsm, "gnn_hybrid", b) for b in
                            ("gnn_hybrid_randomemb", "genie3@gnn_pairs", "scGPT_official_attn@gnn_pairs", "gnn_fm_only")])
        st.markdown(f"**Hybrid GNN, paired tests over the 7 data sets ({lab}; mean of the 7 data-set means)**")
        st.dataframe(tab.style.format({"mean A": "{:.3f}", "mean B": "{:.3f}", "difference": "{:+.3f}",
                                       "p (Wilcoxon)": "{:.3f}"}), hide_index=True, use_container_width=True)
    st.markdown("The released embeddings transfer to genes never labelled in training (versus untrained embeddings, "
                "7 of 7 data sets), and the hybrid beats GENIE3 on the same pairs. It does not beat the plain scGPT "
                "attention read-out, and the GNN on embeddings alone does as well: the classical scores add nothing.")


def page_simulation():
    st.header("Part B: small models on simulated data with a known network")
    st.markdown("33 simulated data sets (our BoolODE re-implementation and SERGIO DS1). scGPT-mini and Geneformer-mini "
                "(2 layers, 64 dimensions) are scored untrained (random init), trained on the data set alone "
                "(from scratch), pretrained on other replicates, and pretrained + fine-tuned.")
    mm = load_csv(str(SIM / "metrics_main.csv"))
    mm = mm[mm.primary]
    label = st.selectbox("Metric ", ["AUROC", "AUPR ratio", "Early precision ratio (EPR)"])
    col = METRICS[label][0]
    s = mm.groupby("method")[col].agg(["mean", "sem"]).reset_index()
    s["ci_low"], s["ci_high"] = s["mean"] - 1.96 * s["sem"], s["mean"] + 1.96 * s["sem"]
    st.altair_chart(dot_ci_chart(s, METRICS[label][2], label, "scGPT_pretrained_pert"), use_container_width=True)
    st.caption("Mean over 33 data sets; whiskers = mean ± 1.96 standard errors. 'random init' = untrained copy.")
    fam = mm[mm.method.isin(["genie3", "pearson", "scGPT_pretrained_pert", "scGPT_scratch_attn", "scGPT_random_attn",
                             "Geneformer_pretrained_attn"])].groupby(["family", "method"])[col].mean().unstack()
    fam.columns = [pretty(c) for c in fam.columns]
    st.markdown(f"**{label} by network family**")
    st.dataframe(fam.style.format("{:.3f}").background_gradient(cmap="Blues", axis=None), use_container_width=True)


def page_live():
    from live_run import list_datasets, run_live, top_edges, NAMES

    st.header("Live run: train a small scGPT now")
    st.markdown("Pick a simulated data set. The app runs Pearson, Spearman and GENIE3, reads attention and knock-out "
                "scores from an **untrained** scGPT-mini, **trains** a scGPT-mini from scratch on the cells "
                "(masked value prediction; the network is never shown to it), reads the same scores again and "
                "evaluates everything against the known network. About 1-2 minutes on a laptop CPU for HSC.")
    reg = list_datasets()
    labels = {r.name: f"{r.name} · {r.kind} · {r.genes} genes, {r.tfs} TFs, {r.true_edges} edges"
              for r in reg.itertuples()}
    names = list(labels)
    c = st.columns([3, 2])
    name = c[0].selectbox("Simulated data set", names, index=names.index("HSC_r0_c1000"), format_func=labels.get)
    steps = c[1].slider("Training steps", 200, 2000, 1000, 100)
    with st.expander("Advanced"):
        a = st.columns(3)
        seed = a[0].number_input("Seed", 0, 99, 0)
        trees = a[1].slider("GENIE3 trees", 50, 500, 300, 50)
        cells = a[2].slider("Cells for the read-outs", 100, 500, 300, 50)
    if st.button("Run", type="primary"):
        bar, msg = st.progress(0.0), st.empty()

        def progress(f, text):
            bar.progress(min(1.0, f))
            msg.write(text)

        st.session_state["live"] = run_live(name, steps=steps, seed=int(seed), genie3_trees=trees,
                                            pert_cells=cells, progress=progress)
        msg.write("Done.")
    res = st.session_state.get("live")
    if res is None:
        return
    st.subheader(f"Results on {res.dataset}: {res.n_cells} cells, {res.n_genes} genes, {res.n_tfs} TFs, "
                 f"{res.n_true} reference edges")
    tab = res.metrics[["method", "group", "auroc", "aupr_ratio", "epr", "auroc_pertf"]].rename(
        columns={"auroc": "AUROC", "aupr_ratio": "AUPR ratio", "epr": "EPR", "auroc_pertf": "within-TF AUROC"})
    left, right = st.columns([3, 2])
    colors = {"trained model": ACCENT, "classical": SLATE, "untrained copy": WARM, "random": LIGHT}
    chart = alt.Chart(tab).mark_bar().encode(
        y=alt.Y("method:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        x=alt.X("AUROC:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("group:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(title=None, orient="top", columns=3)),
        tooltip=["method", alt.Tooltip("AUROC:Q", format=".3f")])
    chance = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="AUROC"))
    left.altair_chart((chart + chance).properties(height=300), use_container_width=True)
    right.dataframe(tab.style.format({c: "{:.3f}" for c in ("AUROC", "AUPR ratio", "EPR", "within-TF AUROC")}),
                    hide_index=True, use_container_width=True)
    if res.loss:
        loss = pd.DataFrame(res.loss, columns=["train", "validation"]).reset_index(names="epoch").melt(
            "epoch", var_name="split", value_name="masked-value loss")
        st.altair_chart(alt.Chart(loss).mark_line().encode(x="epoch:Q", y="masked-value loss:Q", color="split:N")
                        .properties(height=220, title="Training of scGPT-mini"), use_container_width=True)
    st.caption("Seconds per stage: " + ", ".join(f"{k} {v:.0f}" for k, v in res.seconds.items()))
    keys = [k for k in NAMES if k in res.scores]
    key = st.selectbox("Top predicted edges of", keys, format_func=NAMES.get, index=keys.index("scgpt_trained_pert"))
    k = st.slider("Number of edges", 5, max(5, min(40, int(res.mask.sum()))), min(res.n_true, 20))
    edges = top_edges(res, key, k)
    left, right = st.columns([3, 2])
    left.pyplot(draw_network(edges, f"{NAMES[key]} · {res.dataset}"))
    right.metric(f"Precision of the top {k}", f"{edges.in_reference.mean():.0%}",
                 f"{int(edges.in_reference.sum())} of {k} edges in the reference")
    right.dataframe(edges, hide_index=True, use_container_width=True, height=420)


PAGES = {"Overview": page_overview, "Real-data results": page_real, "Network explorer": page_explorer,
         "Hybrid GNN": page_gnn, "Simulation (Part B)": page_simulation, "Live run": page_live}
with st.sidebar:
    st.markdown("### GRNs from foundation models")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("CENG461 · github.com/1atalay1/bioinformatic_proje")
PAGES[page]()
