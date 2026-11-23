#!/usr/bin/env python
"""Run the whole project:  python run_all.py            (full benchmark, ~1-2 h on 4 CPU cores)
                          python run_all.py --quick    (smoke test, a few minutes)
                          python run_all.py --stage analysis   (re-create figures/report from saved results)
"""
import argparse
import copy
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grnfm import pipeline as P  # noqa: E402

STAGES = ["data", "pretrain", "main", "controls", "randinit", "sweep", "hybrid", "large", "rescore", "analysis"]
DEFAULT = ["data", "pretrain", "main", "controls", "randinit", "sweep", "hybrid", "rescore", "analysis"]     # "large" (400-gene case study) is opt-in


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and v and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(P.ROOT, "configs", "default.yaml"))
    ap.add_argument("--quick", action="store_true", help="use configs/quick.yaml overrides")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all"])
    ap.add_argument("--workdir", default=P.ROOT, help="directory that receives data/ and results/ (default: project root)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        merge(cfg, yaml.safe_load(open(os.path.join(P.ROOT, "configs", "quick.yaml"))))
        if a.workdir == P.ROOT:
            a.workdir = "/tmp/grn_quick"
    if a.workers:
        cfg["n_workers"] = a.workers
    os.makedirs(a.workdir, exist_ok=True)
    stages = DEFAULT if "all" in a.stage else a.stage
    t0 = time.time()
    for st in stages:
        P._log(f"=== stage: {st}")
        if st == "data":
            P.stage_data(cfg, a.workdir)
        elif st == "pretrain":
            P.stage_pretrain(cfg, a.workdir)
        elif st == "main":
            P.stage_main(cfg, a.workdir)
        elif st == "sweep":
            P.stage_sweep(cfg, a.workdir)
        elif st == "hybrid":
            P.stage_hybrid(cfg, a.workdir)
        elif st == "controls":
            P.stage_controls(cfg, a.workdir)
        elif st == "rescore":
            P.stage_rescore(cfg, a.workdir)
        elif st == "randinit":
            P.stage_random_controls(cfg, a.workdir)
        elif st == "large":
            P.stage_large(cfg, a.workdir)
        elif st == "analysis":
            from grnfm.analysis.report import stage_analysis
            txt = stage_analysis(cfg, a.workdir)
            print(txt[:6000])
    P._log(f"finished in {(time.time() - t0) / 60:.1f} min -> {a.workdir}")


if __name__ == "__main__":
    main()
