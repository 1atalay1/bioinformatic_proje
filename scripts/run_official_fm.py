#!/usr/bin/env python
"""Evaluate the REAL pre-trained scGPT / Geneformer checkpoints next to the classical baselines on one data set.

All methods are scored on ONE common gene panel (data set genes known to every given model) and against the same
reference edges.  Run on a GPU (Colab: notebooks/colab_real_models.ipynb); weights + data: scripts/download_real_data.py

Examples
  # real BEELINE data set (both Zenodo archives unpacked under external/BEELINE)
  python scripts/run_official_fm.py --beeline-root external/BEELINE --dataset hESC --network ChIP-seq \\
         --scgpt-dir external/models/scGPT_human \\
         --geneformer-dir external/models/Geneformer/Geneformer-V1-10M \\
         --gf-dict-dir external/models/Geneformer/geneformer/gene_dictionaries_30m --random-init-control

  # mouse data sets: add a mouse->human ortholog table (MGI HOM_MouseHumanSequence.rpt)
  ... --dataset mESC --ortholog-map external/HOM_MouseHumanSequence.rpt

  # all reference networks of a data set at once: the models run ONCE (the networks share genes and cells, only the
  # evaluation differs), outputs are still written per network; --skip-existing makes the call a no-op when done
  ... --dataset hESC --networks ChIP-seq Non-specific-ChIP-seq STRING --skip-existing

  # any BEELINE-format directory (ExpressionData.csv + refNetwork.csv)
  python scripts/run_official_fm.py --dataset-dir data/benchmark/HSC_r0_c1000 --scgpt-dir ...

Outputs (``--out``, default results_official/):
  <name>_metrics.csv            one row per method: AUROC, AUPR, AUPR ratio, EPR, within-TF AUROC, ...
  scores/<name>.npz             score matrices ("S|<method>") + gene embeddings ("emb_<model>") + genes / tfs,
                                the format of results/scores/ used by the analysis and hybrid-GNN stages
  datasets/<name>/              the evaluated panel in BEELINE format (grnfm.data.datasets.load_dataset)
  <name>_runinfo.json           genes kept per model, checkpoint key check, timings, settings
  cache/<data set>_<networks>_<n>/   result of every finished step (scGPT, its untrained copy, Geneformer, ...,
                                classical baselines); a re-started run reuses them (--no-cache: off)
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grnfm.baselines import classical as C  # noqa: E402
from grnfm.data import datasets as D  # noqa: E402
from grnfm.data.orthologs import load_ortholog_map  # noqa: E402
from grnfm.evaluation.metrics import edge_metrics, random_baseline_metrics  # noqa: E402
from grnfm.grn.device import auto_device  # noqa: E402
from grnfm.models import official  # noqa: E402


def _gf_dicts(a):
    """(token, median, name->id) dictionary paths from --gf-dict-dir or the three explicit flags."""
    if a.gf_dict_dir:
        def one(pattern):
            hits = sorted(glob.glob(os.path.join(a.gf_dict_dir, pattern)))
            if not hits:
                sys.exit(f"no {pattern} in {a.gf_dict_dir}")
            return hits[0]
        return one("token_dictionary*.pkl"), one("gene_median_dictionary*.pkl"), one("gene_name_id_dict*.pkl")
    if not (a.gf_token_dict and a.gf_median_dict and a.gf_name_id_dict):
        sys.exit("Geneformer needs --gf-dict-dir or --gf-token-dict/--gf-median-dict/--gf-name-id-dict")
    return a.gf_token_dict, a.gf_median_dict, a.gf_name_id_dict


CACHE_VERSION = 1      # bump when a read-out changes, so that cached stage results are recomputed


def _union_dataset(dss: list):
    """One data set holding every candidate regulator / evaluable pair of ``dss`` (same genes and cells).

    The model read-outs of a regulator do not depend on which other regulators are candidates (attention: one column
    per regulator; knock-out / deletion: one regulator at a time, with masks drawn before the regulator loop), so the
    models are run once on this union and every network's rows are sliced out of it - identical to separate runs."""
    if len(dss) == 1:
        return dss[0]
    ref = dss[0]
    for d in dss[1:]:
        if d.genes != ref.genes or d.X.shape != ref.X.shape:
            sys.exit("the reference networks of one data set must share the gene panel - run them separately")
    tf_set = set().union(*[d.tfs for d in dss])
    tfs = [g for g in ref.genes if g in tf_set]
    truth = pd.concat([d.truth for d in dss]).drop_duplicates(["Gene1", "Gene2"]).reset_index(drop=True)
    meta = dict(ref.meta)
    for key in ("eval_regulators", "eval_targets"):
        vals = [d.meta.get(key) for d in dss]
        meta[key] = None if any(v is None for v in vals) else sorted(set().union(*vals))
    name = f"{ref.family}_" + "+".join(_split_net(d.name) for d in dss) + f"_{ref.name.rsplit('_', 1)[-1]}"
    return D.GRNDataset(name, ref.family, ref.kind, list(ref.genes), ref.X, tfs, truth, ref.pseudotime, ref.norm, meta,
                        ref.X_context, ref.context_genes)


def _split_net(name: str) -> str:
    return "_".join(name.split("_")[1:-1]) or name


def _fingerprint(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


class StageCache:
    """Results of the expensive steps, written as soon as a step finishes (on Drive in the Colab notebook), so an
    interrupted run resumes where it stopped.  A cached step is reused only if data set, regulators, gene panel and
    settings are unchanged."""

    def __init__(self, root, enabled=True):
        self.root, self.enabled = root, enabled
        if enabled:
            os.makedirs(root, exist_ok=True)

    def run(self, key, fingerprint, fn):
        path = os.path.join(self.root, f"{key}.npz")
        if self.enabled and os.path.exists(path):
            z = np.load(path)
            if str(z["fingerprint"]) == fingerprint:
                scores = {k[2:]: z[k] for k in z.files if k.startswith("S|")}
                embs = {k[2:]: z[k] for k in z.files if k.startswith("E|")}
                info = json.loads(str(z["info"]))
                info["from_cache"] = True
                print(f"{key}: loaded from cache ({path})")
                return scores, embs, info
            print(f"{key}: cache out of date, recomputing")
        scores, embs, info = fn()
        if self.enabled:
            tmp = path[:-4] + ".part.npz"
            np.savez_compressed(tmp, fingerprint=np.array(fingerprint), info=np.array(json.dumps(info, default=str)),
                                **{f"S|{k}": v for k, v in scores.items()}, **{f"E|{k}": v for k, v in embs.items()})
            os.replace(tmp, path)
        return scores, embs, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--dataset-dir")
    g.add_argument("--beeline-root")
    g.add_argument("--dataset", default="hESC", choices=list(D.BEELINE_DATASETS))
    g.add_argument("--network", default="ChIP-seq", choices=list(D.BEELINE_NETWORKS))
    g.add_argument("--networks", nargs="+", choices=list(D.BEELINE_NETWORKS),
                   help="several reference networks of one data set: the models are run ONCE (same genes and cells) "
                        "and evaluated against each network; outputs are written per network as with --network")
    g.add_argument("--n-top-genes", type=int, default=500, help="BEELINE: TFs + 500 or TFs + 1000")
    g.add_argument("--eval-universe", default="beeline", choices=["beeline", "all"])
    g.add_argument("--input-scale", default="auto", choices=["auto", "log2", "ln", "log10", "counts"],
                   help="scale of ExpressionData.csv (BEELINE: log(TPM/FPKM+1); auto assumes log2)")
    g.add_argument("--ortholog-map", help="mouse->human table (MGI HOM_MouseHumanSequence.rpt or 2-column CSV)")
    g = ap.add_argument_group("models")
    g.add_argument("--scgpt-dir", help="dir with args.json, vocab.json, best_model.pt (scGPT whole-human)")
    g.add_argument("--geneformer-dir", help="e.g. Geneformer/Geneformer-V1-10M")
    g.add_argument("--gf-dict-dir", help="dir with token_dictionary*, gene_median_dictionary*, gene_name_id_dict* .pkl")
    g.add_argument("--gf-token-dict")
    g.add_argument("--gf-median-dict")
    g.add_argument("--gf-name-id-dict")
    g.add_argument("--gf-max-len", type=int, default=2048, help="2048 for V1, 4096 for V2 (capped by the model)")
    g.add_argument("--gf-special-tokens", default="auto", choices=["auto", "yes", "no"],
                   help="<cls>/<eos> (V2 dictionaries have them; auto detects)")
    g.add_argument("--gf-null", default="position_matched", choices=["position_matched", "none"])
    g.add_argument("--gf-layer", type=int, default=-2, help="hidden state for deletion shifts / embeddings")
    g.add_argument("--gf-panel-only", action="store_true", help="rank-encode the panel only (not the transcriptome)")
    g.add_argument("--random-init-control", action="store_true",
                   help="also run every read-out on a randomly initialised copy of each model (untrained control)")
    g = ap.add_argument_group("compute")
    g.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    g.add_argument("--batch-size", type=int, default=8, help="cells per batch for attention / embeddings")
    g.add_argument("--pert-batch-size", type=int, default=64,
                   help="cells per batch for scGPT knock-outs (the random masks depend on it: keep it fixed)")
    g.add_argument("--attn-cells", type=int, default=500)
    g.add_argument("--pert-cells", type=int, default=200)
    g.add_argument("--pert-masks", type=int, default=8)
    g.add_argument("--genie3-trees", type=int, default=300)
    g.add_argument("--n-jobs", type=int, default=2, help="CPU workers for GENIE3 / GRNBoost2 (Colab: 2)")
    g.add_argument("--skip-classical", action="store_true")
    g.add_argument("--no-common-panel", action="store_true", help="let each model keep its own gene set (not advised)")
    ap.add_argument("--out", default="results_official")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do nothing if every requested network already has <name>_metrics.csv in --out")
    ap.add_argument("--no-cache", action="store_true", help="do not keep step results in <out>/cache/")
    a = ap.parse_args()

    dev = auto_device(a.device)
    om = load_ortholog_map(a.ortholog_map)
    nets = a.networks or [a.network]
    if len(nets) > 1 and not a.beeline_root:
        sys.exit("--networks needs --beeline-root")
    if len(nets) > 1 and a.no_common_panel:
        sys.exit("--networks needs one gene panel for all methods: drop --no-common-panel")
    if a.beeline_root:
        dss = [D.load_beeline_real(a.beeline_root, a.dataset, n, a.n_top_genes, eval_universe=a.eval_universe,
                                   input_scale=a.input_scale, keep_context=not a.gf_panel_only) for n in nets]
    elif a.dataset_dir:
        dss = [D.load_dataset(a.dataset_dir) if os.path.exists(os.path.join(a.dataset_dir, "meta.json"))
               else D.load_beeline_dir(a.dataset_dir)]
    else:
        sys.exit("give --dataset-dir or --beeline-root")
    if a.skip_existing and all(os.path.exists(os.path.join(a.out, f"{d.name}_metrics.csv")) for d in dss):
        print("all done before, skipped: " + ", ".join(d.name for d in dss))
        return
    gf = _gf_dicts(a) if a.geneformer_dir else None
    for d in ("scores", "datasets"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    ex = dict(attn_max_cells=a.attn_cells, pert_max_cells=a.pert_cells, pert_masks=a.pert_masks, pert_mask_ratio=0.4,
              batch_size=a.batch_size, pert_batch_size=a.pert_batch_size, gf_null=a.gf_null, gf_layer=a.gf_layer)
    print(f"device: {dev}")

    # ---- one gene panel for every method (the same for every network of the data set)
    pinfo = None
    if not a.no_common_panel and (a.scgpt_dir or gf):
        dss = [official.common_panel(d, a.scgpt_dir, gf, om) for d in dss]
        pinfo = dss[0][1]
        dss = [d for d, _ in dss]
        print("common gene panel:", pinfo)
        if dss[0].n_genes == 0:
            sys.exit("no gene of the data set is known to the models (mouse data set? pass --ortholog-map)")
    for ds in dss:
        M = ds.candidate_mask()
        print(f"{ds.name}: {ds.n_cells} cells x {ds.n_genes} genes, {len(ds.tfs)} candidate regulators "
              f"({len(ds.eval_tf_rows())} evaluated), {int(ds.truth_matrix()[M].sum())} reference edges in {int(M.sum())} pairs")
    U = _union_dataset(dss)
    if len(dss) > 1:
        print(f"models are run once for {len(dss)} networks: {len(U.tfs)} candidate regulators, "
              f"{len(U.eval_tf_rows())} of them evaluated in at least one network")

    # ---- model read-outs on the union, one cached step per model
    cache = StageCache(os.path.join(a.out, "cache", U.name), enabled=not a.no_cache)
    # batch_size (attention / embeddings / deletions) does not change the results (tests), so a cached step stays valid
    # when it is changed, e.g. on a larger GPU; pert_batch_size does change the scGPT knock-out masks and is kept
    ex_fp = dict(ex, batch_size=8)
    base_fp = [CACHE_VERSION, U.name, U.genes, U.tfs, U.eval_tf_rows().tolist(), ex_fp, a.n_top_genes, a.eval_universe,
               a.input_scale, a.ortholog_map, a.gf_panel_only]
    fm_scores, embs, timing, minfo = {}, {}, {}, {}
    runs = [False, True] if a.random_init_control else [False]
    sp = {"auto": "auto", "yes": True, "no": False}[a.gf_special_tokens]
    for rnd in runs:
        sfx = "_randinit" if rnd else ""
        if a.scgpt_dir:
            def do_scgpt(rnd=rnd, sfx=sfx):
                t0 = time.time()
                sub, sc, inf = official.run_official_scgpt(U, a.scgpt_dir, ex, bin_mode="cell", device=dev, ortholog_map=om,
                                                           random_init=rnd, tag=f"scGPT_official{sfx}")
                assert sub.n_genes == U.n_genes or a.no_common_panel
                emb = {f"emb_scGPT_official{sfx}": inf.pop("gene_embeddings")}
                inf["seconds"] = round(time.time() - t0, 1)
                return sc, emb, inf
            sc, em, inf = cache.run(f"scGPT{sfx}", _fingerprint(base_fp, "scGPT", rnd, a.scgpt_dir), do_scgpt)
            fm_scores.update(sc)
            embs.update(em)
            minfo[f"scGPT{sfx}"] = inf
            timing[f"scGPT{sfx}"] = inf.get("seconds")
            print(f"scGPT{sfx}: {len(inf['missing_keys'])} model parameters NOT found in the checkpoint "
                  f"{inf['missing_keys'][:5]}; unused checkpoint keys: {len(inf['unused_checkpoint_keys'])}; {inf.get('seconds')} s")
        if gf:
            def do_gf(rnd=rnd, sfx=sfx):
                t0 = time.time()
                sub, sc, inf = official.run_official_geneformer(U, a.geneformer_dir, *gf, ex, max_len=a.gf_max_len, device=dev,
                                                                ortholog_map=om, random_init=rnd, special_tokens=sp,
                                                                use_context=not a.gf_panel_only, tag=f"Geneformer_official{sfx}")
                assert sub.n_genes == U.n_genes or a.no_common_panel
                emb = {f"emb_Geneformer_official{sfx}": inf.pop("gene_embeddings")}
                inf["seconds"] = round(time.time() - t0, 1)
                return sc, emb, inf
            fp = _fingerprint(base_fp, "Geneformer", rnd, a.geneformer_dir, gf, a.gf_max_len, a.gf_special_tokens)
            sc, em, inf = cache.run(f"Geneformer{sfx}", fp, do_gf)
            fm_scores.update(sc)
            embs.update(em)
            minfo[f"Geneformer{sfx}"] = inf
            timing[f"Geneformer{sfx}"] = inf.get("seconds")
            print(f"Geneformer{sfx}: {inf}")
        if a.no_common_panel and (a.scgpt_dir and gf):
            print("WARNING: --no-common-panel -> a model that dropped genes is scored on its own panel only; its "
                  "metrics are skipped below whenever that panel differs from the data set's")

    # ---- evaluation per network; classical baselines once per distinct regulator set
    classical = {}
    for ds in dss:
        rows = [U.tfs.index(t) for t in ds.tfs] if U is not ds else None
        scores = {m: (S[rows] if rows is not None else S) for m, S in fm_scores.items()}
        ev = ds.eval_tf_rows()
        if rows is not None and len(ev) < len(ds.tfs):
            # knock-outs / deletions of regulators this network does not evaluate stay 0, as in a separate run
            off = np.setdiff1d(np.arange(len(ds.tfs)), ev)
            for m in scores:
                if m.endswith("_pert"):
                    scores[m][off] = 0.0
        info = dict(dataset=ds.name, device=dev, settings=vars(a), mouse_to_human_orthologs=len(om), panel=pinfo,
                    networks_scored_together=[d.name for d in dss], **minfo)
        if not a.skip_classical:
            key = tuple(ds.tfs)
            if key not in classical:
                def do_classical(ds=ds):
                    t0 = time.time()
                    base = C.run_baselines(ds.logX, ds.tf_idx, seed=0, genie3_trees=a.genie3_trees, n_jobs=a.n_jobs)
                    base.pop("random", None)
                    return base, {}, dict(seconds=round(time.time() - t0, 1))
                fp = _fingerprint(CACHE_VERSION, ds.genes, ds.tfs, a.genie3_trees, a.n_top_genes, a.input_scale)
                classical[key] = cache.run(f"classical_{fp}", fp, do_classical)
            base, _, cinf = classical[key]
            scores.update(base)
            scores.update(C.trivial_predictors(ds.logX, ds.tf_idx))
            timing["classical"] = cinf.get("seconds")
        info["seconds"] = timing
        truth, M = ds.truth_matrix(), ds.candidate_mask()
        out_rows = []
        for m, S in scores.items():
            if S.shape != truth.shape:
                print(f"skip {m}: score shape {S.shape} != {truth.shape}")
                continue
            out_rows.append(dict(dataset=ds.name, family=ds.family, kind=ds.kind, method=m, n_genes=ds.n_genes,
                                 **edge_metrics(S, truth, M)))
        out_rows.append(dict(dataset=ds.name, family=ds.family, kind=ds.kind, method="random", n_genes=ds.n_genes,
                             **random_baseline_metrics(truth, M, 50)))
        df = pd.DataFrame(out_rows)
        np.savez_compressed(os.path.join(a.out, "scores", f"{ds.name}.npz"), **{f"S|{k}": v for k, v in scores.items()},
                            **embs, genes=np.array(ds.genes), tfs=np.array(ds.tfs))
        D.save_dataset(ds, os.path.join(a.out, "datasets"))
        json.dump(info, open(os.path.join(a.out, f"{ds.name}_runinfo.json"), "w"), indent=1, default=str)
        df.to_csv(os.path.join(a.out, f"{ds.name}_metrics.csv"), index=False)       # last: marks the run as finished
        cols = ["method", "auroc", "aupr_ratio", "epr", "auroc_pertf"]
        print(f"\n== {ds.name}")
        print(df.sort_values("auroc", ascending=False)[cols].round(3).to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
