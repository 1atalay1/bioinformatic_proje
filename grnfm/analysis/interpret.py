"""Biological / topological interpretation of the inferred networks (Bilge's part).

For the top-k predicted edges of a method (k = number of true edges) every prediction is assigned to ONE category
(first match wins):

    true edge              TF -> g is in the reference network
    reversed               g -> TF is in the reference network (right pair, wrong direction)
    indirect (2 hops)      g is reached from TF through a directed path of exactly two edges (TF -> x -> g)
    distal (3+ hops)       g is reachable from TF only through longer directed paths
    indirect (upstream)    TF is reachable from g through a directed path (g is upstream of TF)
    co-regulated           TF and g share a regulator (siblings) -- the classic false positive of co-expression
    unrelated              none of the above

and the recall of the *true* edges is stratified by motif (sign, feedback loop, mutual inhibition, hub regulator).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

CATEGORIES = ["true edge", "reversed", "indirect (2 hops)", "distal (3+ hops)", "indirect (upstream)", "co-regulated", "unrelated"]


def truth_graph(ds) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(ds.genes)
    for a, b, t in ds.truth[["Gene1", "Gene2", "Type"]].itertuples(index=False):
        if a != b:
            G.add_edge(a, b, sign=t)
    return G


def top_k_pairs(S, mask, k):
    s = np.where(mask, S, -np.inf)
    # stable tie-breaking by flat index keeps results deterministic
    flat = np.argsort(-s, axis=None, kind="stable")[:k]
    return np.unravel_index(flat, s.shape)


def classify_edge(G: nx.DiGraph, a: str, b: str, reach: dict) -> str:
    if G.has_edge(a, b):
        return "true edge"
    if G.has_edge(b, a):
        return "reversed"
    if b in reach[a]:
        two = any(G.has_edge(x, b) for x in G.successors(a))
        return "indirect (2 hops)" if two else "distal (3+ hops)"
    if a in reach[b]:
        return "indirect (upstream)"
    if set(G.predecessors(a)) & set(G.predecessors(b)):
        return "co-regulated"
    return "unrelated"


def error_taxonomy(ds, S: np.ndarray, k: int | None = None) -> dict:
    G = truth_graph(ds)
    reach = {n: nx.descendants(G, n) for n in G}
    mask = ds.candidate_mask()
    k = k or int(ds.truth_matrix().sum())
    ti, gj = top_k_pairs(S, mask, k)
    cats = [classify_edge(G, ds.tfs[i], ds.genes[j], reach) for i, j in zip(ti, gj)]
    return {c: cats.count(c) / max(k, 1) for c in CATEGORIES}


def edge_motifs(ds) -> pd.DataFrame:
    """Annotate every true edge with its motif context."""
    G = truth_graph(ds)
    cyc_edges = set()
    for comp in nx.strongly_connected_components(G):
        if len(comp) > 1:
            cyc_edges |= {(u, v) for u, v in G.subgraph(comp).edges()}
    outdeg = dict(G.out_degree())
    hub_thr = max(3, np.percentile(list(outdeg.values()), 80))
    rows = []
    for u, v, d in G.edges(data=True):
        rows.append(dict(regulator=u, target=v, sign=d.get("sign", "+"),
                         in_feedback_loop=(u, v) in cyc_edges,
                         mutual_inhibition=G.has_edge(v, u) and d.get("sign") == "-" and G[v][u].get("sign") == "-",
                         from_hub=outdeg[u] >= hub_thr,
                         target_self_regulated=G.has_edge(v, v) or any(a == b for a, b in ds.truth[["Gene1", "Gene2"]].itertuples(index=False) if a == v == b)))
    return pd.DataFrame(rows)


def motif_recall(ds, S: np.ndarray) -> pd.DataFrame:
    """Recall within the top-k (k = #true edges) for each motif class."""
    mask = ds.candidate_mask()
    motifs = edge_motifs(ds)
    k = len(motifs)
    ti, gj = top_k_pairs(S, mask, k)
    pred = {(ds.tfs[i], ds.genes[j]) for i, j in zip(ti, gj)}
    motifs["recovered"] = [(r, t) in pred for r, t in zip(motifs.regulator, motifs.target)]
    motifs["sign_class"] = motifs.sign.map(lambda s: "activation" if s == "+" else "repression" if s == "-" else "mixed")
    return motifs


def hub_agreement(ds, S: np.ndarray) -> float:
    """Spearman correlation between predicted and true regulator out-degree (sum of the top-k scores per TF)."""
    from scipy.stats import spearmanr
    mask = ds.candidate_mask()
    M = ds.truth_matrix()
    k = int(M.sum())
    ti, gj = top_k_pairs(S, mask, k)
    pred_out = np.bincount(ti, minlength=len(ds.tfs))
    true_out = M.sum(1)
    if np.std(pred_out) == 0 or np.std(true_out) == 0 or len(true_out) < 4:
        return float("nan")
    return float(spearmanr(pred_out, true_out)[0])


def mutual_inhibition_pairs(ds) -> list[tuple[str, str]]:
    G = truth_graph(ds)
    return [(u, v) for u, v in G.edges() if u < v and G.has_edge(v, u) and G[u][v].get("sign") == "-" and G[v][u].get("sign") == "-"]


def rank_percentile(S: np.ndarray, mask: np.ndarray, i: int, j: int) -> float:
    """Rank of pair (i, j) among all evaluable pairs as a percentile (1.0 = top-ranked)."""
    s = S[mask]
    return float((s < S[i, j]).mean())


def biological_notes(ds, scores: dict[str, np.ndarray], methods: list[str]) -> list[str]:
    """Plain-language observations for the curated networks (mutual-inhibition switches, hubs)."""
    notes = []
    mask = ds.candidate_mask()
    tf_pos = {t: i for i, t in enumerate(ds.tfs)}
    gi = ds.gene_index
    for u, v in mutual_inhibition_pairs(ds):
        line = f"  mutual-inhibition switch {u} -| {v} (both directions are true repressions): percentile rank of {u}->{v} / {v}->{u}"
        parts = []
        for m in methods:
            S = scores[m]
            a = rank_percentile(S, mask, tf_pos[u], gi[v])
            b = rank_percentile(S, mask, tf_pos[v], gi[u])
            parts.append(f"{m}: {a:.2f}/{b:.2f}")
        notes.append(line + "\n      " + "; ".join(parts))
    return notes
