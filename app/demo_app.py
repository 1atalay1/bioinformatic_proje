"""Demo web app for the live class demonstration (Streamlit).

Start it from the repository root:

    pip install -r requirements.txt
    streamlit run app/demo_app.py

Three pages:
  1. Results on real data  - the released models against their untrained copies and GENIE3 (saved results)
  2. Predicted networks    - the top predicted TF -> gene edges of one method on one real data set (saved results)
  3. Live run              - trains a small scGPT on a simulated data set now and scores it (app/live_run.py)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
for p in (ROOT, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from grnfm.analysis.naming import pretty  # noqa: E402

REAL = ROOT / "results_official" / "analysis"
BLUE, ORANGE, SLATE, GREY, INK = "#2A5FC4", "#B8561A", "#5B6B82", "#B8C0CC", "#13233A"
KINDS = {"released model": BLUE, "classical": SLATE, "untrained copy": ORANGE, "null / random": GREY}
METRICS = {"AUROC": ("auroc", "summary_auroc.csv", 0.5), "Early precision ratio (EPR)": ("epr", "summary_epr.csv", 1.0)}

st.set_page_config(page_title="GRNs from single-cell foundation models", layout="wide")


def kind_of(method: str) -> str:
    """Group of a method name; the group sets its colour in the charts."""
    if "randinit" in method:
        return "untrained copy"
    if method.startswith(("scGPT", "Geneformer")):
        return "released model"
    if method in ("tf_expression", "target_expression", "random"):
        return "null / random"
    return "classical"


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(REAL / name)


def draw_network(edges: pd.DataFrame, title: str):
    """Regulators (squares) on the left, targets (circles) on the right; edges in the reference are solid blue."""
    regs, tgts = list(dict.fromkeys(edges["regulator"])), list(dict.fromkeys(edges["target"]))
    pos = {("R", g): (0.0, 1 - i / max(len(regs) - 1, 1)) for i, g in enumerate(regs)}
    pos.update({("T", g): (1.0, 1 - i / max(len(tgts) - 1, 1)) for i, g in enumerate(tgts)})
    n = max(len(regs), len(tgts), 2)
    fig, ax = plt.subplots(figsize=(7, 0.32 * n + 1.2))
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[("R", e.regulator)], pos[("T", e.target)]
        hit = bool(e.in_reference)
        ax.plot([x0, x1], [y0, y1], color=BLUE if hit else "#A7AFBA", ls="-" if hit else (0, (4, 3)),
                lw=2.0 if hit else 1.2, zorder=1)
    for g in regs:
        x, y = pos[("R", g)]
        ax.scatter([x], [y], s=160, marker="s", color=INK, zorder=2)
        ax.text(x - 0.04, y, g, ha="right", va="center", fontsize=9)
    for g in tgts:
        x, y = pos[("T", g)]
        ax.scatter([x], [y], s=90, color="#DCE6F7", edgecolor=INK, zorder=2)
        ax.text(x + 0.04, y, g, ha="left", va="center", fontsize=9)
    ax.plot([], [], color=BLUE, lw=2, label="in the reference network")
    ax.plot([], [], color="#A7AFBA", lw=1.2, ls=(0, (4, 3)), label="not in the reference")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02 + 0.6 / n), ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=24)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------- page 1
def page_results():
    st.header("Released scGPT carries regulatory signal; Geneformer V1-10M does not")
    st.markdown("7 real BEELINE data sets, 22 runs (data set x reference network). Every method scores the same "
                "TF → gene pairs. The **untrained copy** has the same architecture with random weights: "
                "what the released model adds over it was learned in pretraining.")
    label = st.radio("Metric", list(METRICS), horizontal=True)
    col, fname, chance = METRICS[label]

    df = load_csv(fname)
    df["kind"], df["name"] = df["method"].map(kind_of), df["method"].map(pretty)
    order = df.sort_values("mean", ascending=False)["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False))
    color = alt.Color("kind:N", scale=alt.Scale(domain=list(KINDS), range=list(KINDS.values())),
                      legend=alt.Legend(title=None, orient="top"))
    ci = alt.Chart(df).mark_rule(strokeWidth=2).encode(y=y, x=alt.X("ci_low:Q", title=f"mean {label} (95% CI)",
                                                                     scale=alt.Scale(zero=False)), x2="ci_high:Q",
                                                       color=color)
    dots = alt.Chart(df).mark_circle(size=120, opacity=1).encode(
        y=y, x="mean:Q", color=color, tooltip=["name", alt.Tooltip("mean:Q", format=".3f")])
    ref = alt.Chart(pd.DataFrame({"x": [chance]})).mark_rule(strokeDash=[4, 4], color="#8A8985").encode(
        x=alt.X("x:Q", title=f"mean {label} (95% CI)"))
    st.altair_chart((ref + ci + dots).properties(height=100 + 30 * len(df)), use_container_width=True)
    st.caption(f"Dashed line = chance ({chance}). Mean over 22 runs; CI by resampling the 7 data sets.")

    st.subheader("Paired tests over the 7 data sets")
    # each row: method A vs method B over the 7 data sets (mean of each, number of wins, Wilcoxon p)
    rvc = load_csv("released_vs_controls.csv").query("metric == @col").set_index(["a", "b"])
    pairs = [("scGPT_official_attn", "scGPT_official_randinit_attn"), ("scGPT_official_attn", "genie3"),
             ("scGPT_official_pert", "scGPT_official_randinit_pert"),
             ("Geneformer_official_attn", "Geneformer_official_randinit_attn"),
             ("Geneformer_official_pert", "Geneformer_official_randinit_pert")]
    tab = pd.DataFrame([{"comparison": f"{pretty(a)} vs {pretty(b)}", "A": rvc.loc[(a, b)].mean_a,
                         "B": rvc.loc[(a, b)].mean_b, "A wins": f"{int(rvc.loc[(a, b)].ds_wins)} of 7",
                         "p (Wilcoxon)": rvc.loc[(a, b)].p_datasets} for a, b in pairs])
    st.dataframe(tab.style.format({"A": "{:.3f}", "B": "{:.3f}", "p (Wilcoxon)": "{:.3f}"}), hide_index=True,
                 use_container_width=True)
    st.caption("p = 0.016 is the smallest p possible with 7 data sets: A wins on all 7.")


# ----------------------------------------------------------------------------------------------- page 2
@st.cache_data
def known_regulators() -> pd.DataFrame:
    """Section 6 of REPORT_official.txt: how many of each method's top-10 targets of a well-known TF are reference targets."""
    text = (REAL / "REPORT_official.txt").read_text(encoding="utf-8")
    sec = text.split("6. WELL-KNOWN REGULATORS", 1)[-1].split("\n7. ", 1)[0]
    rows, run = [], None
    for line in sec.splitlines():
        if line.startswith("["):
            run = line.strip("[]")
        m = re.match(r"\s+(\S+) \((\d+) reference targets in the panel\): (.*)", line)
        if m and run and int(m.group(2)) > 0:
            row = {"run": run, "TF": m.group(1)}
            row.update(dict(part.rsplit(": ", 1) for part in m.group(3).split(" | ")))
            rows.append(row)
    return pd.DataFrame(rows)


def page_networks():
    st.header("Which edges does each method put at the top?")
    te = load_csv("top_edges.csv")
    runs = sorted(te.dataset.unique())
    c = st.columns([2, 2, 1])
    run = c[0].selectbox("Data set and reference network", runs, index=runs.index("mDC_STRING_500"))
    methods = sorted(te[te.dataset == run].method.unique(), key=lambda m: (list(KINDS).index(kind_of(m)), m))
    method = c[1].selectbox("Method", methods, format_func=pretty, index=methods.index("scGPT_official_attn"))
    k = c[2].slider("Top edges", 5, 20, 20)
    # rank 1 = the method's most confident edge; in_reference tells whether it is a known edge
    edges = te[(te.dataset == run) & (te.method == method)].nsmallest(k, "rank")
    left, right = st.columns([3, 2])
    left.pyplot(draw_network(edges, f"{pretty(method)} · {run}"))
    right.metric(f"Top {k} edges in the reference", f"{int(edges.in_reference.sum())} of {k}",
                 f"precision {edges.in_reference.mean():.0%}")
    right.dataframe(edges[["rank", "regulator", "target", "in_reference"]], hide_index=True,
                    use_container_width=True, height=420)

    kr = known_regulators()
    kr = kr[kr.run == run]
    if len(kr):
        st.subheader("Well-known regulators of this cell type: reference targets among each method's top 10")
        st.dataframe(kr.drop(columns="run"), hide_index=True, use_container_width=True)


# ----------------------------------------------------------------------------------------------- page 3
def page_live():
    from live_run import DATASETS, NAMES, run_live, top_edges

    st.header("Live run: train a small scGPT now and read its network")
    st.markdown(
        "1. **Classical methods** (Pearson, Spearman, GENIE3) score every TF → gene pair.\n"
        "2. A small scGPT (**scGPT-mini**: 2 layers, 64 dimensions) is created and read out while still **untrained**.\n"
        "3. The same model is **trained from scratch** on the cells: it learns to predict hidden expression values; "
        "the network is never shown to it.\n"
        "4. The trained model is read out again: **attention** and in-silico **knock-out**.\n"
        "5. Every method is scored against the **known network** of the simulation.")
    reg = pd.read_csv(ROOT / "data" / "benchmark" / "registry.csv").set_index("name")
    c = st.columns([3, 2])
    name = c[0].selectbox("Simulated data set", DATASETS, format_func=lambda d: (
        f"{d} · {reg.loc[d, 'genes']} genes, {reg.loc[d, 'true_edges']} known edges, {reg.loc[d, 'cells']} cells"))
    steps = c[1].slider("Training steps", 200, 2000, 1000, 100,
                        help="More steps = a better trained model and a longer run (1000 steps: about 1-1.5 min of training).")
    if st.button("Run", type="primary"):
        bar, msg = st.progress(0.0), st.empty()

        def progress(fraction, text):
            bar.progress(min(1.0, fraction))
            msg.write(text)

        # the result is kept in session_state, so changing a widget below does not start the run again
        st.session_state["live"] = run_live(name, steps=steps, progress=progress)
    res = st.session_state.get("live")
    if res is None:
        return

    st.subheader(f"{res.dataset}: {res.n_cells} cells, {res.n_genes} genes, {res.n_true} known edges")
    tab = res.metrics[["method", "group", "auroc", "aupr_ratio", "epr"]].rename(
        columns={"auroc": "AUROC", "aupr_ratio": "AUPR ratio", "epr": "EPR"})
    colors = {"trained model": BLUE, "classical": SLATE, "untrained copy": ORANGE, "random": GREY}
    bars = alt.Chart(tab).mark_bar().encode(
        y=alt.Y("method:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        x=alt.X("AUROC:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("group:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(title=None, orient="top", columns=2)),
        tooltip=["method", alt.Tooltip("AUROC:Q", format=".3f")])
    chance = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="AUROC"))
    left, right = st.columns([3, 2])
    left.altair_chart((bars + chance).properties(height=340), use_container_width=True)
    loss = pd.DataFrame(res.loss, columns=["train", "validation"]).reset_index(names="epoch").melt(
        "epoch", var_name="cells", value_name="masked-value loss")
    right.altair_chart(alt.Chart(loss).mark_line().encode(x="epoch:Q", y="masked-value loss:Q", color="cells:N")
                       .properties(height=300, title="Training: the loss falls as the model learns"),
                       use_container_width=True)
    st.dataframe(tab.drop(columns="group").style.format({"AUROC": "{:.3f}", "AUPR ratio": "{:.2f}", "EPR": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("Chance: AUROC 0.5, AUPR ratio and EPR 1.  Seconds: "
               + ", ".join(f"{k} {v:.0f}" for k, v in res.seconds.items()))

    st.subheader("Top predicted edges")
    keys = list(res.scores)
    c = st.columns([3, 1])
    key = c[0].selectbox("Method", keys, format_func=NAMES.get, index=keys.index("trained_pert"))
    k = c[1].slider("Edges", 5, int(res.mask.sum()), min(res.n_true, 20))
    edges = top_edges(res, key, k)
    left, right = st.columns([3, 2])
    left.pyplot(draw_network(edges, f"{NAMES[key]} · {res.dataset}"))
    right.metric(f"Top {k} edges in the known network", f"{int(edges.in_reference.sum())} of {k}",
                 f"precision {edges.in_reference.mean():.0%}")


PAGES = {"1 · Results on real data": page_results, "2 · Predicted networks": page_networks, "3 · Live run": page_live}
with st.sidebar:
    st.markdown("### Do scGPT and Geneformer learn gene regulation?")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("CENG461 term project  \n"
               "Osman Gazi Atalay · 23118080703  \n"
               "Mustafa Emir Ceran · 24118080702  \n"
               "Bilge Nur Çelik · 24118080701")
PAGES[page]()
