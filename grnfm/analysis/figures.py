"""Publication-style figures (matplotlib, PNG).  Thin marks, recessive grid, direct labels, tables saved as CSV."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import stats as S
from .naming import GRID, GROUP_COLORS, INK, INK2, SURFACE, group, pretty

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#e34948", "#f0efec", "#2a78d6"])


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "font.family": "DejaVu Sans",
    })


_style()


def _save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def _legend_groups(ax, groups, loc="lower right"):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in groups], loc=loc, fontsize=8)


# ---------------------------------------------------------------------------------------------- summary bars
def fig_summary(df, metric, methods, path, title, chance=None, cluster=None):
    """``cluster``: data set name -> cluster label for a cluster bootstrap CI (see stats.summary_table)."""
    T = S.summary_table(df, metric, methods, cluster=cluster).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(T) + 1.2))
    cols = [GROUP_COLORS[group(m)] for m in T.method]
    y = np.arange(len(T))
    ax.barh(y, T["mean"], color=cols, height=0.62)
    ax.errorbar(T["mean"], y, xerr=[T["mean"] - T.ci_low, T.ci_high - T["mean"]], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
    for yi, (m, v, r) in enumerate(zip(T["mean"], T["mean"], T.avg_rank)):
        ax.text(T.ci_high.iloc[yi] + 0.025 * max(T["mean"]), yi, f"{v:.2f}  (rank {r:.1f})", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [pretty(m) for m in T.method])
    if chance is not None:
        ax.axvline(chance, color=INK2, lw=0.8, ls="--")
        ax.text(chance, len(T) - 0.4, " chance", fontsize=7.5, color=INK2, va="bottom")
    ax.set_xlabel(f"mean {metric.replace('_', ' ')} over data sets (95% bootstrap CI)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, T.ci_high.max() * 1.35)
    _legend_groups(ax, [g for g in GROUP_COLORS if g in {group(m) for m in T.method}])
    T.iloc[::-1].to_csv(path.replace(".png", ".csv"), index=False)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------- heatmaps
def fig_heatmap(df, metric, methods, path, title, center=None):
    M = S.score_matrix(df, metric, methods)
    order = sorted(M.index, key=lambda n: (df.loc[df.dataset == n, "family"].iloc[0], n))
    M = M.loc[order]
    fig, ax = plt.subplots(figsize=(0.62 * M.shape[1] + 2.4, 0.2 * M.shape[0] + 1.6))
    if center is not None:
        norm = TwoSlopeNorm(vcenter=center, vmin=min(M.values.min(), center - 0.05), vmax=max(M.values.max(), center + 0.05))
        im = ax.imshow(M.values, aspect="auto", cmap=DIV, norm=norm)
    else:
        im = ax.imshow(M.values, aspect="auto", cmap=SEQ, vmin=0, vmax=np.nanpercentile(M.values, 98))
    ax.set_xticks(range(M.shape[1]), [pretty(m) for m in M.columns], rotation=55, ha="right", fontsize=7.5)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    thr = (np.nanmax(M.values) + np.nanmin(M.values)) / 2
    if M.shape[0] <= 45:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                dark_bg = (v > (center or 0) + 0.3 * (np.nanmax(M.values) - (center or 0))) if center is not None else v > thr
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if dark_bg else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(metric.replace("_", " "), color=INK2)
    ax.set_title(title)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------- CD diagram
def fig_cd(df, metric, methods, path, title, alpha=0.05):
    """Demsar critical-difference diagram: lower average rank (better) on the left."""
    M = S.score_matrix(df, metric, methods)
    ranks = S.average_ranks(M).sort_values()
    n, k = M.shape
    cd = S.nemenyi_cd(n, k, alpha)
    vals, names = ranks.values, list(ranks.index)
    # cliques of methods that are not significantly different
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    half = (k + 1) // 2
    step = 0.62
    top = -(0.45 + 0.32 * len(cliques))
    fig, ax = plt.subplots(figsize=(9.4, 0.5 * half + 0.35 * len(cliques) + 1.8))
    lo, hi = 1, k
    ax.set_xlim(lo - 3.9, hi + 3.9)
    ax.set_ylim(top - half * step - 0.3, 1.5)
    ax.axis("off")
    ax.hlines(0, lo, hi, color=INK2, lw=1)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [0, 0.14], color=INK2, lw=0.9)
        ax.text(r, 0.28, str(r), ha="center", fontsize=8, color=INK2)
    ax.hlines(1.15, lo, lo + cd, color=INK, lw=2.2)
    ax.text(lo + cd / 2, 1.28, f"critical difference {cd:.2f}", ha="center", fontsize=8)
    for q, (i, j) in enumerate(cliques):                              # bars: not significantly different
        ax.hlines(-0.32 * (q + 1) + 0.0, vals[i] - 0.05, vals[j] + 0.05, color=INK, lw=3)
    for idx, (m, r) in enumerate(zip(names, vals)):
        left = idx < half
        slot = idx if left else (k - 1 - idx)                         # worst rank gets the top slot on the right
        y = top - slot * step
        c = GROUP_COLORS[group(m)]
        xe = lo - 0.35 if left else hi + 0.35
        ax.plot([r, r], [0, y], color=c, lw=1.3)
        ax.plot([r, xe], [y, y], color=c, lw=1.3)
        ax.text(xe + (-0.12 if left else 0.12), y, f"{pretty(m)}  ({r:.2f})", ha="right" if left else "left", va="center", fontsize=8)
    fr = S.friedman(M)
    ax.set_title(f"{title}\nFriedman p = {fr['p']:.2g}, {n} data sets; methods joined by a bar are not significantly different (Nemenyi, alpha = {alpha})",
                 fontsize=9, loc="left")
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------- generic grouped bars
def fig_grouped(df, metric, rows, cols, path, title, ylabel=None, chance=None, row_label=lambda x: x):
    """rows: list of (label, [methods...]) -> bars grouped by label; one bar per method (colored by FM family)."""
    M = S.score_matrix(df, metric)
    fig, ax = plt.subplots(figsize=(1.3 * len(rows) + 3.5, 3.6))
    w = 0.8 / max(len(cols), 1)
    handles = []
    for ci, (cname, cmap_) in enumerate(cols):
        vals, errs = [], []
        for label, methods in rows:
            m = methods[ci]
            if m in M.columns:
                mean, lo, hi = S.bootstrap_ci(M[m])
            else:
                mean, lo, hi = np.nan, np.nan, np.nan
            vals.append(mean)
            errs.append((mean - lo, hi - mean))
        x = np.arange(len(rows)) + (ci - (len(cols) - 1) / 2) * w
        bars = ax.bar(x, vals, width=w * 0.9, color=cmap_, label=cname)
        ax.errorbar(x, vals, yerr=np.array(errs).T, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
        for xi, v in zip(x, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2, bbox=dict(fc=SURFACE, ec='none', pad=0.6))
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    if chance is not None:
        ax.axhline(chance, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel(ylabel or metric.replace("_", " "))
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, ncol=min(len(cols), 4), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------- sweeps
def fig_sweep(df, metric, methods, xcol, path, title, xlabel, xlog=False):
    """Mean metric (over data sets) vs. a condition; dashed = trained from scratch, solid = other.  The numbers
    (with bootstrap CIs) are written next to the figure as CSV."""
    d = df[df.method.isin(methods)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ends, table = [], []
    xs = sorted(d[xcol].unique())
    for m in methods:
        g = d[d.method == m].groupby(xcol)[metric]
        mean = g.mean().reindex(xs)
        for x in xs:
            v = d[(d.method == m) & (d[xcol] == x)][metric].to_numpy()
            if len(v):
                mm, lo, hi = S.bootstrap_ci(v, 800)
                table.append(dict(method=m, **{xcol: x}, mean=mm, ci_low=lo, ci_high=hi, n=len(v)))
        c = GROUP_COLORS[group(m)]
        ls = "--" if (m == "random" or "scratch" in m) else "-"
        ax.plot(xs, mean, color=c, lw=1.9 if m != "random" else 1.0, ls=ls, marker="o", ms=4.5, mfc=SURFACE, mew=1.4)
        ends.append((float(mean.iloc[-1]), m, c, xs[-1]))
    ends.sort()
    last = -9
    span = max(e[0] for e in ends) - min(e[0] for e in ends) + 1e-9
    for v, m, c, x in ends:                                 # direct labels with simple collision avoidance
        y = max(v, last + 0.045 * span)
        ax.text(x, y, "  " + pretty(m), color=INK, fontsize=7.5, va="center")
        last = y
    if xlog:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title)
    ax.margins(x=0.35)
    ax.grid(axis="x", visible=False)
    pd.DataFrame(table).to_csv(path.replace(".png", ".csv"), index=False)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------- taxonomy
TAX_COLORS = {"true edge": "#1baf7a", "reversed": "#eb6834", "indirect (2 hops)": "#eda100", "distal (3+ hops)": "#f6d27a",
              "indirect (upstream)": "#c98500", "co-regulated": "#6250d6", "unrelated": "#b9b8b2"}


def fig_taxonomy(tax: pd.DataFrame, path, title):
    """tax: rows=method, columns=categories (fractions of the top-k predictions)."""
    order = [c for c in TAX_COLORS if c in tax.columns]
    T = tax[order].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 0.34 * len(T) + 1.5))
    left = np.zeros(len(T))
    for c in order:
        ax.barh(range(len(T)), T[c], left=left, color=TAX_COLORS[c], height=0.7, edgecolor=SURFACE, linewidth=1.5, label=c)
        for i, (l, v) in enumerate(zip(left, T[c])):
            if v >= 0.08:
                ax.text(l + v / 2, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5, color="white" if c in ("true edge", "co-regulated") else INK)
        left += T[c].values
    ax.set_yticks(range(len(T)), [pretty(m) for m in T.index], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the top-k predicted edges (k = number of true edges), %-labels")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.18))
    return _save(fig, path)
