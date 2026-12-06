"""Display names, method groups and colours (categorical palette validated with the dataviz validator)."""
from __future__ import annotations

# categorical slots: blue, orange, aqua, violet, magenta  + neutral gray for the random control
GROUP_COLORS = {
    "co-expression": "#2a78d6",
    "tree ensemble": "#eb6834",
    "scGPT-mini": "#1baf7a",
    "Geneformer-mini": "#6250d6",
    "hybrid GNN": "#e87ba4",
    "random": "#8a8985",
    # released checkpoints (scripts/run_official_fm.py) - never shown in the same figure as the mini models
    "scGPT": "#1baf7a",
    "Geneformer": "#6250d6",
    "untrained control": "#b9b8b2",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

CLASSICAL = ["pearson", "spearman", "mutual_info", "genie3", "grnboost2"]
FM_PRIMARY = ["scGPT_pretrained_attn", "scGPT_pretrained_pert", "Geneformer_pretrained_attn", "Geneformer_pretrained_pert"]
MAIN_METHODS = CLASSICAL + FM_PRIMARY + ["random"]

_BASE = {"pearson": "Pearson", "spearman": "Spearman", "mutual_info": "Mutual information", "genie3": "GENIE3",
         "grnboost2": "GRNBoost2", "random": "Random", "tf_expression": "TF expression only (null)",
         "target_expression": "Target expression only (null)"}
_REGIME = {"random": "random init", "scratch": "from scratch", "pretrained": "pretrained", "pretrained_ft": "pretrained + fine-tuned"}
_READ = {"attn": "attention", "pert": "perturbation"}


def group(method: str) -> str:
    method = method.replace("_pooled", "").replace("@gnn_pairs", "")
    if method in ("pearson", "spearman", "mutual_info"):
        return "co-expression"
    if method in ("genie3", "grnboost2"):
        return "tree ensemble"
    if method.startswith(("scGPT_official", "Geneformer_official")):
        return "untrained control" if "_randinit" in method else method.split("_", 1)[0]
    if method.startswith("scGPT"):
        return "scGPT-mini"
    if method.startswith("Geneformer"):
        return "Geneformer-mini"
    if method.startswith("gnn"):
        return "hybrid GNN"
    return "random"


def pretty(method: str) -> str:
    if method.endswith("_pooled"):
        return pretty(method[: -len("_pooled")]) + " [data-matched control]"
    if method.endswith("@gnn_pairs"):            # scored on the test pairs of the gene-disjoint GNN protocol
        return pretty(method[: -len("@gnn_pairs")]) + " [GNN test pairs]"
    if method in _BASE:
        return _BASE[method]
    if method.startswith("gnn_"):
        return "GNN " + method[4:].replace("_", " ")
    base, _, var = method.partition("@")
    parts = base.split("_", 1)
    if len(parts) == 2 and parts[0] in ("scGPT", "Geneformer"):
        regime, read = parts[1].rsplit("_", 1)
        if regime.startswith("official"):        # released checkpoint, not a mini model
            ctl = "untrained copy" if regime.endswith("randinit") else "released weights"
            return f"{parts[0]} {_READ.get(read, read)} ({ctl})" + (f" [{var}]" if var else "")
        s = f"{parts[0]}-mini {_READ.get(read, read)} ({_REGIME.get(regime, regime)})"
        return s + (f" [{var}]" if var else "")
    return method
