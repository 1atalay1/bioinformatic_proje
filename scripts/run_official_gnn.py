#!/usr/bin/env python
"""Hybrid GNN on the REAL BEELINE runs: released scGPT + Geneformer gene embeddings + classical GRN priors.

The same model as on the simulated data (``grnfm/hybrid/gnn.py``, Bilge's part), now with the embeddings of the
released checkpoints that ``scripts/run_official_fm.py`` stored next to the scores:

  node features   [scGPT whole-human embedding (512) | Geneformer V1-10M embedding (256) | mean, sd, zero fraction]
  prior graph     kNN graph of the consensus of the classical scores (Pearson, MI, GENIE3, GRNBoost2) - no labels
  edge features   rank-normalised classical scores of each TF -> gene pair
  label           the pair is an edge of the reference network

Evaluation: LEAVE-ONE-DATA-SET-OUT within one reference network type.  For each network (ChIP-seq,
Non-specific-ChIP-seq, STRING) and each data set, the model is trained on the other data sets of that network (one
of them only for early stopping) and scores the held-out data set, whose cells, genes and labels it never saw.  The
embeddings of one released model live in one space for every data set, which is what makes the transfer possible.
lofgof exists for mESC only and is skipped.

Variants (ablation, as on the simulated data): ``prior_only`` (classical edge features only), ``fm_only``
(embeddings only), ``gnn_graph_only`` (embeddings + prior graph), ``hybrid`` (everything) and ``hybrid_randomemb``
(the hybrid with the embeddings of the UNTRAINED model copies: does the pretrained knowledge help?).

    python scripts/run_official_gnn.py --results results_official [--device cuda]

Writes ``<results>/hybrid/<run>_metrics.csv`` (methods ``gnn_<variant>``), read by ``scripts/analyze_official.py``.
Training pairs are subsampled (``--train-pairs`` per data set, positives and negatives alike); the held-out data set
is always scored on all of its evaluable pairs.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grnfm.data import datasets as D  # noqa: E402
from grnfm.evaluation.metrics import edge_metrics, rank_normalise  # noqa: E402
from grnfm.hybrid import gnn  # noqa: E402

PRIORS = ("pearson", "mutual_info", "genie3", "grnboost2")
NETWORKS = ("ChIP-seq", "Non-specific-ChIP-seq", "STRING")
VARIANTS = ("prior_only", "fm_only", "gnn_graph_only", "hybrid")


def load_run(results: str, name: str):
    """(data set, scores npz) of one run, or None when its files are missing."""
    d_path, z_path = os.path.join(results, "datasets", name), os.path.join(results, "scores", f"{name}.npz")
    if not (os.path.isdir(d_path) and os.path.exists(z_path)):
        return None
    ds, z = D.load_dataset(d_path), np.load(z_path)
    if list(z["genes"]) != ds.genes:
        raise ValueError(f"{name}: genes of the scores and of the saved data set differ")
    return ds, z


def build_graph(ds, z, emb_suffix: str, knn: int, max_pairs: int | None, seed: int):
    """Graph tensors of one run.  ``emb_suffix`` '' = released embeddings, '_randinit' = untrained copies.
    ``max_pairs`` subsamples the labelled pairs (training graphs); None keeps every evaluable pair."""
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()
    prior = [z[f"S|{m}"] for m in PRIORS]
    edge = np.stack([rank_normalise(S, mask) for S in prior], -1)        # ranks over ALL evaluable pairs
    X = ds.logX
    stats = np.stack([X.mean(0), X.std(0), (ds.X == 0).mean(0)], 1)
    emb = np.concatenate([z[f"emb_{fm}_official{emb_suffix}"] for fm in ("scGPT", "Geneformer")], 1)
    A = gnn.build_prior_graph(prior, tf_idx, ds.n_genes, k=knn)
    m = mask
    if max_pairs and mask.sum() > max_pairs:
        rng = np.random.default_rng(seed)
        flat = np.flatnonzero(mask)
        m = np.zeros_like(mask)
        m.flat[rng.choice(flat, max_pairs, replace=False)] = True
    return gnn.make_graph(np.concatenate([emb, stats], 1), A, edge, truth, m, tf_idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_official", help="--out directory of run_official_fm.py")
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--device", default="auto", help="auto (cuda when available), cuda or cpu")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3, help="independent initialisations averaged per prediction")
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--train-pairs", type=int, default=60000, help="labelled pairs per training data set (0 = all)")
    a = ap.parse_args()
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    out_dir = os.path.join(a.results, "hybrid")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.path.basename(f)[: -len("_metrics.csv")] for f in glob.glob(os.path.join(a.results, "*_metrics.csv")))
    print(f"device: {dev}; {len(names)} runs in {a.results}")
    for net in a.networks:
        runs = [n for n in names if "_".join(n.split("_")[1:-1]) == net]
        loaded = {n: load_run(a.results, n) for n in runs}
        runs = [n for n in runs if loaded[n] is not None]
        if len(runs) < 3:
            print(f"{net}: {len(runs)} data sets with scores and data - need >= 3 (train, early stopping, held out); skipped")
            continue
        t0 = time.time()
        full = {n: gnn.graph_to(build_graph(*loaded[n], "", a.knn, None, 0), dev) for n in runs}
        full_rnd = {n: gnn.graph_to(build_graph(*loaded[n], "_randinit", a.knn, None, 0), dev) for n in runs}
        cap = a.train_pairs or None
        sub = {n: gnn.graph_to(build_graph(*loaded[n], "", a.knn, cap, i), dev) for i, n in enumerate(runs)}
        sub_rnd = {n: gnn.graph_to(build_graph(*loaded[n], "_randinit", a.knn, cap, i), dev) for i, n in enumerate(runs)}
        for h, held in enumerate(runs):
            val = runs[(h + 1) % len(runs)]
            train = [n for n in runs if n not in (held, val)]
            kw = dict(hidden=a.hidden, epochs=a.epochs)
            mats = {}
            for v in VARIANTS:
                mats[v] = np.mean([gnn.predict_matrix(gnn.train_link_model(v, [sub[n] for n in train], sub[val], seed=sd, **kw),
                                                      full[held]) for sd in range(a.seeds)], 0)
            mats["hybrid_randomemb"] = np.mean([gnn.predict_matrix(gnn.train_link_model("hybrid", [sub_rnd[n] for n in train],
                                                                                         sub_rnd[val], seed=sd, **kw),
                                                                    full_rnd[held]) for sd in range(a.seeds)], 0)
            ds = loaded[held][0]
            truth, mask = ds.truth_matrix(), ds.candidate_mask()
            rows = [dict(dataset=ds.name, family=ds.family, kind=ds.kind, method=f"gnn_{m}", n_genes=ds.n_genes,
                         n_train_datasets=len(train), early_stopping_dataset=val, **edge_metrics(S, truth, mask))
                    for m, S in mats.items()]
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(out_dir, f"{held}_metrics.csv"), index=False)
            print(f"{held}: trained on {', '.join(train)}  ->  " +
                  "  ".join(f"{r['method'][4:]} {r['auroc']:.3f}" for r in rows) + "  (AUROC)", flush=True)
        print(f"{net}: {len(runs)} held-out data sets in {(time.time() - t0) / 60:.1f} min")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
