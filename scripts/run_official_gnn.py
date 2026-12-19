#!/usr/bin/env python
"""Hybrid GNN on the REAL BEELINE runs: released scGPT + Geneformer gene embeddings + classical GRN priors.

The same model as on the simulated data (``grnfm/hybrid/gnn.py``, Bilge's part), now with the embeddings of the
released checkpoints that ``scripts/run_official_fm.py`` stored next to the scores:

  node features   [scGPT whole-human embedding (512) | Geneformer V1-10M embedding (256) | mean, sd, zero fraction]
  prior graph     kNN graph of the consensus of the classical scores (Pearson, MI, GENIE3, GRNBoost2) - no labels
  edge features   rank-normalised classical scores of each TF -> gene pair
  label           the pair is an edge of the reference network

Evaluation: LEAVE-ONE-DATA-SET-OUT within one reference network type, GENE-DISJOINT.
  For each network (ChIP-seq, Non-specific-ChIP-seq, STRING) and each data set, the model is trained on the other
  data sets of that network (one of them only for early stopping) and scores the held-out data set.

  Holding out a data set separates the cells, not the labels: Non-specific ChIP-seq and STRING are one network per
  species and the three mHSC data sets share one ChIP-seq network, so most reference edges of a held-out data set are
  reference edges of a training data set as well.  Any gene-specific node feature - even the embedding of an untrained
  model - then lets the model memorise which genes are hubs of the reference.  (First run without a gene split: AUROC
  0.73 for the hybrid, 0.71 with untrained embeddings, and no gain on the four networks that occur in one data set.)

  Therefore the genes are split into ``--gene-folds`` folds by their human symbol (mouse genes via the MGI orthologs,
  so a gene has one fold in every data set of both species).  For fold k the model is trained and early-stopped only
  on pairs whose regulator AND target lie outside fold k, and scores the pairs of the held-out data set whose regulator
  AND target lie in fold k: no label of a scored gene was seen in training.  The folds' scores are pooled.  The
  evaluated pairs are the same-fold pairs (about 1/K of all); GENIE3, scGPT attention, Pearson and the TF-expression
  null are scored on exactly these pairs as references (methods ``<method>@gnn_pairs``).  ``--gene-folds 1``
  reproduces the first, label-sharing protocol.

Variants (ablation, as on the simulated data): ``prior_only`` (classical edge features only), ``fm_only``
(embeddings only), ``gnn_graph_only`` (embeddings + prior graph), ``hybrid`` (everything) and ``hybrid_randomemb``
(the hybrid with the embeddings of the UNTRAINED model copies: does the pretrained knowledge help?).

    python scripts/run_official_gnn.py --results results_official [--device cuda]

Writes ``<results>/hybrid/<run>_metrics.csv`` (methods ``gnn_<variant>`` and ``<reference>@gnn_pairs``), read by
``scripts/analyze_official.py``.  Column ``shared_pos_frac``: share of the held-out reference edges that are reference
edges of another data set of the same network (what the gene split protects against).  lofgof exists for mESC only
and is skipped.  Training pairs are subsampled (``--train-pairs`` per data set and fold).
"""
import argparse
import glob
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grnfm.data import datasets as D  # noqa: E402
from grnfm.data.orthologs import load_ortholog_map  # noqa: E402
from grnfm.evaluation.metrics import edge_metrics, rank_normalise  # noqa: E402
from grnfm.hybrid import gnn  # noqa: E402

PRIORS = ("pearson", "mutual_info", "genie3", "grnboost2")
NETWORKS = ("ChIP-seq", "Non-specific-ChIP-seq", "STRING")
VARIANTS = ("prior_only", "fm_only", "gnn_graph_only", "hybrid")
REFERENCES = ("genie3", "scGPT_official_attn", "pearson", "tf_expression")
DEFAULT_ORTHOLOGS = os.path.join("external", "HOM_MouseHumanSequence.rpt")


def load_run(results: str, name: str):
    """(data set, scores npz) of one run, or None when its files are missing."""
    d_path, z_path = os.path.join(results, "datasets", name), os.path.join(results, "scores", f"{name}.npz")
    if not (os.path.isdir(d_path) and os.path.exists(z_path)):
        return None
    ds, z = D.load_dataset(d_path), np.load(z_path)
    if list(z["genes"]) != ds.genes:
        raise ValueError(f"{name}: genes of the scores and of the saved data set differ")
    return ds, z


def gene_keys(ds, orthologs) -> list[str]:
    """One identity per gene across data sets and species: the human symbol in upper case (mouse genes through the
    ortholog map, else their own symbol)."""
    mouse = ds.family.startswith("m")
    return [(orthologs.get(g, g) if mouse else g).upper() for g in ds.genes]


def gene_folds(keys: list[str], k: int) -> np.ndarray:
    """Fold of every gene, a fixed function of its identity (the same in every data set)."""
    # crc32 is a fixed hash (unlike Python's hash(), which changes between sessions), so the split is reproducible
    if k <= 1:
        return np.zeros(len(keys), dtype=int)
    return np.array([zlib.crc32(s.encode()) % k for s in keys])


def positive_pairs(ds, keys) -> set:
    """Reference edges among the evaluable pairs, as (regulator identity, target identity)."""
    T = (ds.truth_matrix() > 0) & ds.candidate_mask()
    return {(keys[ds.tf_idx[a]], keys[j]) for a, j in zip(*np.nonzero(T))}


def build_graph(ds, z, emb_suffix: str, knn: int):
    """Graph tensors of one run on all evaluable pairs.  ``emb_suffix`` '' = released embeddings, '_randinit' =
    untrained copies."""
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()
    prior = [z[f"S|{m}"] for m in PRIORS]
    # edge features: one column per classical method, ranks in [0, 1]
    edge = np.stack([rank_normalise(S, mask) for S in prior], -1)        # ranks over ALL evaluable pairs
    X = ds.logX
    # simple expression statistics per gene: mean, standard deviation and dropout (zero) fraction
    stats = np.stack([X.mean(0), X.std(0), (ds.X == 0).mean(0)], 1)
    # 512 scGPT + 256 Geneformer dimensions per gene
    emb = np.concatenate([z[f"emb_{fm}_official{emb_suffix}"] for fm in ("scGPT", "Geneformer")], 1)
    A = gnn.build_prior_graph(prior, tf_idx, ds.n_genes, k=knn)
    return gnn.make_graph(np.concatenate([emb, stats], 1), A, edge, truth, mask, tf_idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_official", help="--out directory of run_official_fm.py")
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--device", default="auto", help="auto (cuda when available), cuda or cpu")
    ap.add_argument("--gene-folds", type=int, default=3, help="gene-disjoint folds (1 = no gene split, labels shared)")
    ap.add_argument("--ortholog-map", default=DEFAULT_ORTHOLOGS,
                    help="mouse -> human table that gives mouse and human genes one identity (skipped if missing)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3, help="independent initialisations averaged per prediction")
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--train-pairs", type=int, default=60000,
                    help="labelled pairs per training data set and fold (0 = all)")
    a = ap.parse_args()
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    K = max(1, a.gene_folds)
    om = load_ortholog_map(a.ortholog_map if a.ortholog_map and os.path.exists(a.ortholog_map) else None)
    out_dir = os.path.join(a.results, "hybrid")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.path.basename(f)[: -len("_metrics.csv")] for f in glob.glob(os.path.join(a.results, "*_metrics.csv")))
    print(f"device: {dev}; {len(names)} runs in {a.results}; {K} gene-disjoint fold(s); "
          f"{len(om)} mouse -> human orthologs")
    if K == 1:
        print("WARNING: --gene-folds 1 - genes scored in a held-out data set may be labelled in training")
    cap = a.train_pairs or None
    kw = dict(hidden=a.hidden, epochs=a.epochs)
    for net in a.networks:
        # run names look like <dataset>_<network>_<n genes>, e.g. mDC_STRING_500; keep the runs of this network
        runs = [n for n in names if "_".join(n.split("_")[1:-1]) == net]
        loaded = {n: load_run(a.results, n) for n in runs}
        runs = [n for n in runs if loaded[n] is not None]
        if len(runs) < 3:
            print(f"{net}: {len(runs)} data sets with scores and data - need >= 3 (train, early stopping, held out); skipped")
            continue
        t0 = time.time()
        keys = {n: gene_keys(loaded[n][0], om) for n in runs}
        fold = {n: gene_folds(keys[n], K) for n in runs}
        pos = {n: positive_pairs(loaded[n][0], keys[n]) for n in runs}
        # one graph per run with the released embeddings ('') and one with the untrained ones ('_randinit')
        full = {(n, s): gnn.graph_to(build_graph(*loaded[n], s, a.knn), dev) for n in runs for s in ("", "_randinit")}
        # labelled pairs per data set and fold: training (regulator and target outside the fold, subsampled) and
        # scoring (regulator and target inside the fold); the same pairs for released and untrained embeddings
        train_keep, test_keep = {}, {}
        for i, n in enumerate(runs):
            p = full[(n, "")]["pairs"].cpu().numpy()
            fr, ft = fold[n][p[:, 0]], fold[n][p[:, 1]]
            for k in range(K):
                inside = (fr == k) & (ft == k)
                keep = np.ones(len(p), bool) if K == 1 else (fr != k) & (ft != k)
                if cap and keep.sum() > cap:
                    idx = np.random.default_rng(1000 * i + k).choice(np.flatnonzero(keep), cap, replace=False)
                    keep = np.zeros(len(p), bool)
                    keep[idx] = True
                train_keep[(n, k)], test_keep[(n, k)] = keep, inside
        part = {}
        for (n, s), g in full.items():
            for k in range(K):
                part[(n, s, k, "train")] = gnn.select_pairs(g, train_keep[(n, k)])
                part[(n, s, k, "test")] = gnn.select_pairs(g, test_keep[(n, k)])
        # leave-one-data-set-out: the next data set in the list is used only for early stopping
        for h, held in enumerate(runs):
            val = runs[(h + 1) % len(runs)]
            train = [n for n in runs if n not in (held, val)]
            ds, z = loaded[held]
            truth, mask = ds.truth_matrix(), ds.candidate_mask()
            ftf = fold[held][ds.tf_idx]
            M = mask & (ftf[:, None] == fold[held][None, :])                 # the scored (same-fold) pairs
            mats = {v: np.zeros(truth.shape) for v in VARIANTS + ("hybrid_randomemb",)}
            for k in range(K):
                if len(part[(held, "", k, "test")]["y"]) == 0:
                    continue
                # all variants use the released embeddings; the hybrid is trained once more on the untrained ones
                for s, variants in (("", VARIANTS), ("_randinit", ("hybrid",))):
                    tr = [part[(n, s, k, "train")] for n in train if len(part[(n, s, k, "train")]["y"])]
                    vg, te = part[(val, s, k, "train")], part[(held, s, k, "test")]
                    for v in variants:
                        P = np.mean([gnn.predict_matrix(gnn.train_link_model(v, tr, vg, seed=sd, **kw), te)
                                     for sd in range(a.seeds)], 0)
                        mats["hybrid_randomemb" if s else v] += P
            # leakage check: share of the held-out reference edges that also appear in a training data set
            others = set().union(*(pos[n] for n in runs if n != held))
            shared = len(pos[held] & others) / max(1, len(pos[held]))
            common = dict(dataset=ds.name, family=ds.family, kind=ds.kind, n_genes=ds.n_genes, n_train_datasets=len(train),
                          early_stopping_dataset=val, gene_folds=K, n_eval_pairs=int(M.sum()),
                          shared_pos_frac=round(shared, 4))
            rows = [dict(common, method=f"gnn_{m}", **edge_metrics(S, truth, M)) for m, S in mats.items()]
            # references scored on exactly the same pairs as the GNN, so the comparison is fair
            rows += [dict(common, method=f"{m}@gnn_pairs", **edge_metrics(z[f"S|{m}"], truth, M))
                     for m in REFERENCES if f"S|{m}" in z.files]
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{held}_metrics.csv"), index=False)
            print(f"{held}: trained on {', '.join(train)}; {int(M.sum())} scored pairs; {100 * shared:.0f}% of its "
                  f"reference edges are reference edges of another data set  ->  "
                  + "  ".join(f"{r['method'].replace('gnn_', '')} {r['auroc']:.3f}" for r in rows) + "  (AUROC)", flush=True)
        print(f"{net}: {len(runs)} held-out data sets in {(time.time() - t0) / 60:.1f} min")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
