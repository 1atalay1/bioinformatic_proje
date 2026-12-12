"""Live run of the demo app: the whole pipeline on one simulated data set, on the laptop CPU (about 1.5 minutes).

1. classical methods (Pearson, Spearman, GENIE3) score every TF -> gene pair;
2. a small scGPT-style model ("scGPT-mini", same architecture as in Part B) is created and, still untrained, read out:
   attention (target gene -> TF) and in-silico knock-out (TF value set to 0);
3. the same model is trained from scratch on the cells by masked value prediction (the network is never shown to it);
4. the trained model is read out again;
5. every score matrix is evaluated against the known network on the same pairs (AUROC, AUPR ratio, EPR).

Command line: python app/live_run.py HSC_r0_c1000 [training steps]
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # the grnfm package lives in the repository root
    sys.path.insert(0, str(ROOT))

from grnfm.baselines import classical as C                                   # noqa: E402
from grnfm.data.datasets import load_dataset                                 # noqa: E402
from grnfm.evaluation.metrics import edge_metrics, random_baseline_metrics   # noqa: E402
from grnfm.grn import attention as A, perturbation as PT                     # noqa: E402
from grnfm.models import pretrain as P_                                      # noqa: E402

BENCHMARK = ROOT / "data" / "benchmark"
# the ten simulated networks of Part B (first replicate, 1000 cells); HSC is the default of the demo
DATASETS = ["HSC_r0_c1000", "GSD_r0_c1000", "VSC_r0_c1000", "mCAD_r0_c1000", "LI_r0_c1000", "LL_r0_c1000",
            "CY_r0_c1000", "BF_r0_c1000", "BFC_r0_c1000", "TF_r0_c1000"]
MODEL = dict(d_model=64, nlayers=2, nhead=4, d_hid=128, dropout=0.1, n_bins=51)   # as configs/default.yaml
NAMES = {"pearson": "Pearson", "spearman": "Spearman", "genie3": "GENIE3",
         "trained_attn": "scGPT-mini attention (trained now)",
         "trained_pert": "scGPT-mini knock-out (trained now)",
         "untrained_attn": "scGPT-mini attention (untrained copy)",
         "untrained_pert": "scGPT-mini knock-out (untrained copy)",
         "random": "Random"}
GROUP = {"pearson": "classical", "spearman": "classical", "genie3": "classical",
         "trained_attn": "trained model", "trained_pert": "trained model",
         "untrained_attn": "untrained copy", "untrained_pert": "untrained copy", "random": "random"}


@dataclass
class LiveResult:
    dataset: str
    n_cells: int
    n_genes: int
    n_true: int
    metrics: pd.DataFrame       # one row per method
    scores: dict                # method -> TF x gene score matrix
    genes: list
    tfs: list
    truth: np.ndarray
    mask: np.ndarray
    loss: list                  # (train, validation) masked-value loss per epoch
    seconds: dict


def _readouts(model, enc, tf_idx):
    """Attention (target query -> TF key, mean over layers and heads) and knock-out scores of one model."""
    model.eval()
    att = A.attention_scores(A.extract_scgpt_attention(model, enc, "full", max_cells=500), tf_idx)
    ko, _ = PT.scgpt_perturbation(model, enc, tf_idx, 300, 8, 0.4)
    return att[A.PRIMARY_ATTENTION], ko


def run_live(name: str = "HSC_r0_c1000", steps: int = 1000, seed: int = 0, progress=None) -> LiveResult:
    say = progress or (lambda fraction, message: None)
    secs = {}
    ds = load_dataset(str(BENCHMARK / name))
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()

    t = time.time()
    say(0.05, "1/5 Classical methods: Pearson, Spearman, GENIE3")
    scores = C.run_baselines(ds.logX, tf_idx, methods=("pearson", "spearman", "genie3"), seed=seed,
                             genie3_trees=300, n_jobs=1)
    scores.pop("random", None)          # scored below as the mean of 20 random draws
    secs["classical methods"] = time.time() - t

    vs, vg = P_.build_vocab([ds])
    enc = P_.encode_dataset(ds, vs, vg, MODEL["n_bins"], "global")

    def new_model():
        return P_.new_scgpt(vs, MODEL["d_model"], MODEL["nlayers"], MODEL["nhead"], MODEL["d_hid"],
                            MODEL["dropout"], MODEL["n_bins"], seed)

    t = time.time()
    say(0.25, "2/5 Untrained scGPT-mini: attention and knock-out read-outs")
    scores["untrained_attn"], scores["untrained_pert"] = _readouts(new_model(), enc, tf_idx)
    secs["untrained read-outs"] = time.time() - t

    t = time.time()
    say(0.35, f"3/5 Training scGPT-mini from scratch: {steps} steps of masked value prediction")
    model = new_model()
    loss = P_.train_scgpt(model, [enc], epochs=1, patience=10_000, seed=seed, min_steps=steps)
    secs["training"] = time.time() - t

    t = time.time()
    say(0.85, "4/5 Trained scGPT-mini: attention and knock-out read-outs")
    scores["trained_attn"], scores["trained_pert"] = _readouts(model, enc, tf_idx)
    secs["trained read-outs"] = time.time() - t

    say(0.95, "5/5 Scoring every method against the known network")
    rows = [dict(key=k, method=NAMES[k], group=GROUP[k], **edge_metrics(S, truth, mask)) for k, S in scores.items()]
    rows.append(dict(key="random", method=NAMES["random"], group="random",
                     **random_baseline_metrics(truth, mask, n_draws=20, seed=seed)))
    metrics = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    say(1.0, "Done")
    return LiveResult(dataset=name, n_cells=ds.n_cells, n_genes=ds.n_genes, n_true=int(truth[mask].sum()),
                      metrics=metrics, scores=scores, genes=list(ds.genes), tfs=[ds.genes[i] for i in tf_idx],
                      truth=truth, mask=mask, loss=loss, seconds=secs)


def top_edges(res: LiveResult, key: str, k: int) -> pd.DataFrame:
    """The k highest-scored TF -> gene pairs of one method, with whether each is in the known network."""
    S = np.where(res.mask, res.scores[key], -np.inf)
    r, c = np.unravel_index(np.argsort(-S, axis=None, kind="stable")[:k], S.shape)
    return pd.DataFrame({"rank": np.arange(1, len(r) + 1), "regulator": [res.tfs[i] for i in r],
                         "target": [res.genes[j] for j in c], "in_reference": res.truth[r, c].astype(bool)})


if __name__ == "__main__":
    res = run_live(sys.argv[1] if len(sys.argv) > 1 else "HSC_r0_c1000",
                   steps=int(sys.argv[2]) if len(sys.argv) > 2 else 1000,
                   progress=lambda f, m: print(m, flush=True))
    print(res.metrics[["method", "auroc", "aupr_ratio", "epr"]].round(3).to_string(index=False))
    print({k: round(v) for k, v in res.seconds.items()})
