#!/usr/bin/env python
"""Evaluate the REAL pre-trained scGPT / Geneformer checkpoints (plus the classical baselines) on one data set.

Needs network-downloaded weights (see scripts/download_real_data.sh) -- they could not be downloaded in the sandbox
in which this project was developed, so this script has only been exercised with mock checkpoints (tests/).

Examples
  # real BEELINE experimental data set (Zenodo archive unpacked to ~/BEELINE-data)
  python scripts/run_official_fm.py --beeline-root ~/BEELINE-data --dataset hESC --network ChIP-seq \\
         --scgpt-dir ~/models/scGPT_human \\
         --geneformer-dir ~/models/Geneformer/Geneformer-V1-10M --gf-token-dict token_dictionary_gc30M.pkl \\
         --gf-median-dict gene_median_dictionary_gc30M.pkl --gf-name-id-dict gene_name_id_dict_gc30M.pkl

  # any BEELINE-format directory (ExpressionData.csv + refNetwork.csv)
  python scripts/run_official_fm.py --dataset-dir data/benchmark/HSC_r0_c1000 --scgpt-dir ~/models/scGPT_human
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grnfm.baselines import classical as C  # noqa: E402
from grnfm.data import datasets as D  # noqa: E402
from grnfm.evaluation.metrics import edge_metrics, random_baseline_metrics  # noqa: E402
from grnfm.models import official  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir")
    ap.add_argument("--beeline-root")
    ap.add_argument("--dataset", default="hESC")
    ap.add_argument("--network", default="ChIP-seq", choices=["ChIP-seq", "Non-specific-ChIP-seq", "STRING", "lofgof"])
    ap.add_argument("--n-top-genes", type=int, default=500)
    ap.add_argument("--scgpt-dir")
    ap.add_argument("--geneformer-dir")
    ap.add_argument("--gf-token-dict")
    ap.add_argument("--gf-median-dict")
    ap.add_argument("--gf-name-id-dict")
    ap.add_argument("--attn-cells", type=int, default=500)
    ap.add_argument("--pert-cells", type=int, default=200)
    ap.add_argument("--out", default="results_official")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.beeline_root:
        ds = D.load_beeline_real(a.beeline_root, a.dataset, a.network, a.n_top_genes)
    elif a.dataset_dir:
        ds = D.load_dataset(a.dataset_dir) if os.path.exists(os.path.join(a.dataset_dir, "meta.json")) else D.load_beeline_dir(a.dataset_dir)
    else:
        sys.exit("give --dataset-dir or --beeline-root")
    ex = dict(attn_max_cells=a.attn_cells, pert_max_cells=a.pert_cells, pert_masks=8, pert_mask_ratio=0.4)
    print(f"{ds.name}: {ds.n_cells} cells x {ds.n_genes} genes, {len(ds.tfs)} TFs, {int(ds.truth_matrix().sum())} reference edges")

    results = {}                                   # method -> (sub-dataset, score matrix)
    if a.scgpt_dir:
        sub, sc, info = official.run_official_scgpt(ds, a.scgpt_dir, ex, bin_mode="cell")
        print("scGPT:", info)
        results.update({k: (sub, v) for k, v in sc.items()})
    if a.geneformer_dir:
        sub, sc, info = official.run_official_geneformer(ds, a.geneformer_dir, a.gf_token_dict, a.gf_median_dict, a.gf_name_id_dict, ex)
        print("Geneformer:", info)
        results.update({k: (sub, v) for k, v in sc.items()})
    # classical baselines on the SAME gene set as each foundation model (genes unknown to the model are dropped for it)
    rows = []
    subs = {id(s): s for s, _ in results.values()} or {0: ds}
    for s in subs.values():
        base = C.run_baselines(s.logX, s.tf_idx, seed=0, n_jobs=4)
        truth, mask = s.truth_matrix(), s.candidate_mask()
        scores = {k: v for k, (ss, v) in results.items() if ss is s}
        for m, S in {**base, **scores}.items():
            r = edge_metrics(S, truth, mask) if m != "random" else random_baseline_metrics(truth, mask, 50)
            rows.append(dict(dataset=s.name, gene_panel=f"{s.n_genes} genes", method=m, **r))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"{ds.name}_metrics.csv"), index=False)
    print(df[["gene_panel", "method", "auroc", "aupr", "aupr_ratio", "epr"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
