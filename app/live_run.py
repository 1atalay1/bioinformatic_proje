"""Live run for the demo app: one simulated data set, scored end to end in a few seconds to a few minutes.

Trains a small scGPT-style model from scratch on the cells of the chosen data set (masked value prediction; the
reference network is never used), reads its attention and in-silico knock-out scores, and evaluates them next to the
same read-outs of an untrained copy and the classical methods, all on the same TF-gene pairs.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark"
if str(ROOT) not in sys.path:          # the grnfm package lives in the repository root
    sys.path.insert(0, str(ROOT))

# same architecture as the Part B mini models (configs/default.yaml, section model)
MODEL = dict(d_model=64, nlayers=2, nhead=4, d_hid=128, dropout=0.1, n_bins=51)

NAMES = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "genie3": "GENIE3",
    "scgpt_trained_attn": "scGPT-mini attention (trained now)",
    "scgpt_trained_pert": "scGPT-mini perturbation (trained now)",
    "scgpt_untrained_attn": "scGPT-mini attention (untrained copy)",
    "scgpt_untrained_pert": "scGPT-mini perturbation (untrained copy)",
    "random": "Random (mean of 20 draws)",
}
GROUP = {
    "pearson": "classical", "spearman": "classical", "genie3": "classical",
    "scgpt_trained_attn": "trained model", "scgpt_trained_pert": "trained model",
    "scgpt_untrained_attn": "untrained copy", "scgpt_untrained_pert": "untrained copy",
    "random": "random",
}


@dataclass
class LiveResult:
    dataset: str
    n_cells: int
    n_genes: int
    n_tfs: int
    n_true: int
    metrics: pd.DataFrame
    scores: dict[str, np.ndarray]
    genes: list[str]
    tfs: list[str]
    truth: np.ndarray
    mask: np.ndarray
    loss: list[tuple[float, float]] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)


def list_datasets() -> pd.DataFrame:
    """The simulated data sets shipped in data/benchmark (registry.csv), main group only."""
    reg = pd.read_csv(BENCHMARK / "registry.csv")
    reg = reg[reg.group == "main"].copy()
    return reg[["name", "family", "kind", "cells", "genes", "tfs", "true_edges", "density"]].reset_index(drop=True)


def _readouts(model, enc, tf_idx, attn_cells, pert_cells, pert_masks):
    from grnfm.grn import attention as A, perturbation as PT
    model.eval()
    att = A.attention_scores(A.extract_scgpt_attention(model, enc, "full", max_cells=attn_cells), tf_idx)
    pert, _ = PT.scgpt_perturbation(model, enc, tf_idx, pert_cells, pert_masks, 0.4)
    return att[A.PRIMARY_ATTENTION], pert


def run_live(name: str, steps: int = 1000, seed: int = 0, attn_cells: int = 500, pert_cells: int = 300,
             pert_masks: int = 8, genie3_trees: int = 300,
             progress: Callable[[float, str], None] | None = None) -> LiveResult:
    """Score one simulated data set with every method; ``progress(fraction, message)`` reports each stage."""
    import torch
    from grnfm.baselines import classical as C
    from grnfm.data.datasets import load_dataset
    from grnfm.evaluation.metrics import edge_metrics, random_baseline_metrics
    from grnfm.models import pretrain as P_

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    say = progress or (lambda f, m: None)
    secs: dict[str, float] = {}

    say(0.02, "Loading the data set")
    ds = load_dataset(str(BENCHMARK / name))
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()

    t = time.time()
    say(0.05, "Classical methods: Pearson, Spearman, GENIE3")
    scores = C.run_baselines(ds.logX, tf_idx, methods=("pearson", "spearman", "genie3"), seed=seed,
                             genie3_trees=genie3_trees, n_jobs=1)
    scores.pop("random", None)          # the random baseline is scored below as the mean of 20 draws
    secs["classical"] = time.time() - t

    vs, vg = P_.build_vocab([ds])
    enc = P_.encode_dataset(ds, vs, vg, MODEL["n_bins"], "global")

    def new_model():
        return P_.new_scgpt(vs, MODEL["d_model"], MODEL["nlayers"], MODEL["nhead"], MODEL["d_hid"],
                            MODEL["dropout"], MODEL["n_bins"], seed)

    t = time.time()
    say(0.25, "Untrained copy: attention and knock-out read-outs")
    scores["scgpt_untrained_attn"], scores["scgpt_untrained_pert"] = _readouts(
        new_model(), enc, tf_idx, attn_cells, pert_cells, pert_masks)
    secs["untrained read-outs"] = time.time() - t

    t = time.time()
    say(0.35, f"Training scGPT-mini from scratch ({steps} optimiser steps, masked value prediction)")
    model = new_model()
    hist = P_.train_scgpt(model, [enc], epochs=1, patience=10_000, seed=seed, min_steps=steps)
    secs["training"] = time.time() - t

    t = time.time()
    say(0.80, "Trained model: attention and knock-out read-outs")
    scores["scgpt_trained_attn"], scores["scgpt_trained_pert"] = _readouts(
        model, enc, tf_idx, attn_cells, pert_cells, pert_masks)
    secs["trained read-outs"] = time.time() - t

    say(0.95, "Scoring every method against the reference network")
    rows = []
    for key, S in scores.items():
        m = edge_metrics(S, truth, mask)
        rows.append(dict(key=key, method=NAMES[key], group=GROUP[key], **m))
    rnd = random_baseline_metrics(truth, mask, n_draws=20, seed=seed)
    rows.append(dict(key="random", method=NAMES["random"], group=GROUP["random"], **rnd))
    metrics = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    say(1.0, "Done")
    return LiveResult(dataset=name, n_cells=ds.n_cells, n_genes=ds.n_genes, n_tfs=len(tf_idx),
                      n_true=int(truth[mask].sum()), metrics=metrics, scores=scores, genes=list(ds.genes),
                      tfs=[ds.genes[i] for i in tf_idx], truth=truth, mask=mask, loss=hist, seconds=secs)


def top_edges(res: LiveResult, key: str, k: int) -> pd.DataFrame:
    """The k highest-scored candidate pairs of one method, with whether each is a reference edge."""
    S = np.where(res.mask, res.scores[key], -np.inf)
    flat = np.argsort(-S, axis=None, kind="stable")[:k]
    r, c = np.unravel_index(flat, S.shape)
    return pd.DataFrame({"rank": np.arange(1, len(r) + 1), "regulator": [res.tfs[i] for i in r],
                         "target": [res.genes[j] for j in c], "score": S[r, c],
                         "in_reference": res.truth[r, c].astype(bool)})


if __name__ == "__main__":   # quick check: python app/live_run.py HSC_r0_c1000
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "HSC_r0_c1000"
    res = run_live(name, progress=lambda f, m: print(f"{f:4.0%} {m}", flush=True))
    print(res.metrics[["method", "auroc", "aupr_ratio", "epr"]].to_string(index=False))
    print({k: round(v, 1) for k, v in res.seconds.items()})
