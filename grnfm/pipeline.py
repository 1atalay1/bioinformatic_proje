"""End-to-end experiment pipeline.

Stages (``python run_all.py --stage ...``)
    data      generate / copy all benchmark data sets into  data/benchmark/  (BEELINE format)
    pretrain  pooled pre-training of the mini scGPT / Geneformer models (leave-replicate-out folds)
    main      all methods on all data sets  -> results/metrics_main.csv, results/scores/*.npz
    sweep     data-size and dropout sweeps (conditions under which methods win / lose)
    hybrid    hybrid GNN with out-of-fold evaluation
    analysis  statistics, figures, interpretation, interactive network, report
"""
from __future__ import annotations

import json
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path: str | None = None) -> dict:
    path = path or os.path.join(ROOT, "configs", "default.yaml")
    with open(path) as fh:
        return yaml.safe_load(fh)


def paths(cfg, root=ROOT):
    p = dict(root=root, bench=os.path.join(root, "data", "benchmark"), results=os.path.join(root, "results"))
    p["scores"] = os.path.join(p["results"], "scores")
    p["ckpt"] = os.path.join(p["results"], "checkpoints")
    p["figs"] = os.path.join(p["results"], "figures")
    for k in ("bench", "results", "scores", "ckpt", "figs"):
        os.makedirs(p[k], exist_ok=True)
    return p


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================== stage: data
def stage_data(cfg, root=ROOT, quick=False):
    from .data import datasets as D
    P = paths(cfg, root)
    dc = cfg["data"]
    sergio_root = dc.get("sergio_dir") or os.environ.get("SERGIO_DATA")
    specs = [dict(s, group="main") for s in D.benchmark_specs(dc)]
    for fam, reps in dc.get("sergio_large", {}).items():
        specs += [dict(source="sergio", family=fam, rep=r, n_cells=dc.get("sergio_cells", 1000), group="large") for r in range(reps)]
    sw = cfg["sweep"]
    for fam in sw["families"]:                                  # data-size / dropout sweeps
        for r in range(sw["replicates"]):
            for n in sw["n_cells"]:
                if n != dc["n_cells"]:
                    specs.append(dict(source="boolode", family=fam, rep=r, n_cells=n, group="sweep"))
            for dr in sw["dropout"]:
                if dr > 0:
                    specs.append(dict(source="boolode", family=fam, rep=r, n_cells=dc["n_cells"], dropout=dr, group="sweep"))
    registry = []
    for spec in specs:
        name = None
        try:
            ds = D.build_from_spec(spec, sergio_root)
        except (FileNotFoundError, OSError, TypeError):
            # SERGIO sources not available -> reuse previously generated copies shipped in data/benchmark
            fam, rep = spec["family"], spec["rep"]
            cand = f"{fam}_r{rep}"
            shipped = os.path.join(ROOT, "data", "benchmark", cand)
            if not os.path.isdir(os.path.join(P["bench"], cand)) and os.path.isdir(shipped):
                import shutil
                shutil.copytree(shipped, os.path.join(P["bench"], cand))
            if os.path.isdir(os.path.join(P["bench"], cand)):
                d = D.load_dataset(os.path.join(P["bench"], cand))
                registry.append(dict(name=cand, group=spec["group"], family=fam, rep=rep,
                                     **{k: v for k, v in d.summary().items() if k in ("cells", "genes", "tfs", "true_edges", "density", "kind")}))
                continue
            raise
        D.save_dataset(ds, P["bench"])
        registry.append(dict(name=ds.name, group=spec["group"], family=ds.family, rep=spec["rep"], **{k: v for k, v in ds.summary().items() if k in ("cells", "genes", "tfs", "true_edges", "density", "kind")}))
        _log(f"data set {ds.name}: {ds.n_cells} cells x {ds.n_genes} genes, {int(ds.truth_matrix().sum())} true edges")
    reg = pd.DataFrame(registry)
    reg.to_csv(os.path.join(P["bench"], "registry.csv"), index=False)
    return reg


def load_registry(cfg, root=ROOT) -> pd.DataFrame:
    return pd.read_csv(os.path.join(paths(cfg, root)["bench"], "registry.csv"))


def load_ds(name, cfg, root=ROOT):
    from .data.datasets import load_dataset
    return load_dataset(os.path.join(paths(cfg, root)["bench"], name))


# ============================================================================ model factories
def make_vocabs(cfg, root=ROOT):
    """Token vocabularies built from *all* data sets (gene names only; no expression information)."""
    from .models import pretrain as P_
    P = paths(cfg, root)
    f = os.path.join(P["ckpt"], "vocab.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    reg = load_registry(cfg, root)
    ds_all = [load_ds(n, cfg, root) for n in reg.drop_duplicates("name")["name"]]
    seen, uniq = set(), []
    for d in ds_all:
        if (d.family, tuple(d.genes)) not in seen:
            seen.add((d.family, tuple(d.genes)))
            uniq.append(d)
    out = P_.build_vocab(uniq)
    pickle.dump(out, open(f, "wb"))
    return out


def make_model(fm, cfg, vocab_sc, vocab_gf, seed=0):
    from .models import pretrain as P_
    m = cfg["model"]
    if fm == "scGPT":
        return P_.new_scgpt(vocab_sc, m["d_model"], m["nlayers"], m["nhead"], m["d_hid"], m["dropout"], m["n_bins"], seed)
    return P_.new_geneformer(vocab_gf, m["d_model"], m["nlayers"], m["nhead"], m["d_hid"], dropout=m["dropout"], seed=seed)


def ckpt_path(P, fm, fold):
    return os.path.join(P["ckpt"], f"{fm.lower()}_fold{fold}.pt")


def encode(ds, cfg, vocab_sc, vocab_gf):
    from .models import pretrain as P_
    return P_.encode_dataset(ds, vocab_sc, vocab_gf, cfg["model"]["n_bins"], cfg["model"]["bin_mode"])


# ============================================================================== stage: pretrain
def _pretrain_task(args):
    import torch
    torch.set_num_threads(1)
    fm, fold, cfg, root = args
    from .models import pretrain as P_
    P = paths(cfg, root)
    vs, vg = make_vocabs(cfg, root)
    reg = load_registry(cfg, root)
    R = cfg["data"]["replicates"]
    main = reg[reg.group == "main"]
    corpus = []
    for _, r in main.iterrows():
        if int(r.rep) % R == fold:
            continue                                             # held-out replicate
        enc = encode(load_ds(r["name"], cfg, root), cfg, vs, vg)
        cap = cfg["pretrain"]["max_cells_per_dataset"]
        enc.train_idx = enc.train_idx[:cap]
        corpus.append(enc)
    model = make_model(fm, cfg, vs, vg, seed=fold)
    t0 = time.time()
    pc = cfg["pretrain"]
    if fm == "scGPT":
        hist = P_.train_scgpt(model, corpus, epochs=pc["scgpt_epochs"], seed=fold, patience=pc["patience"], log_every=5, tag=f"fold{fold}")
    else:
        hist = P_.train_geneformer(model, corpus, len(vg), epochs=pc["geneformer_epochs"], seed=fold, patience=pc["patience"], log_every=5, tag=f"fold{fold}")
    import torch as T
    T.save(model.state_dict(), ckpt_path(P, fm, fold))
    return dict(fm=fm, fold=fold, epochs=len(hist), cells=sum(len(e.train_idx) for e in corpus), datasets=len(corpus),
                val_loss=float(hist[-1][1]), seconds=round(time.time() - t0, 1))


def stage_pretrain(cfg, root=ROOT):
    P = paths(cfg, root)
    make_vocabs(cfg, root)
    R = cfg["data"]["replicates"]
    tasks = [(fm, f, cfg, root) for f in range(R) for fm in ("scGPT", "Geneformer")]
    with ProcessPoolExecutor(min(cfg["n_workers"], len(tasks))) as ex:
        rows = list(ex.map(_pretrain_task, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P["results"], "pretraining_log.csv"), index=False)
    _log("pre-training finished:\n" + df.to_string(index=False))
    return df


# ================================================================================ stage: main
def _fm_scores(fm, regime, ds, enc, cfg, vs, vg, P, fold, ex, init_seed=0, primary_only=False):
    """All score matrices (primary + variants) of one foundation model in one regime."""
    import torch
    from .grn import attention as A, embeddings as E, perturbation as PT
    from .models import pretrain as P_
    tf_idx = ds.tf_idx
    model = make_model(fm, cfg, vs, vg, seed=init_seed)
    fc = cfg["finetune"]
    seed = 0
    hist = None
    if regime in ("pretrained", "pretrained_ft"):
        model.load_state_dict(torch.load(ckpt_path(P, fm, fold)))
    if regime == "scratch":
        hist = (P_.train_scgpt(model, [enc], epochs=fc["scratch_epochs"], patience=fc["patience"], seed=seed, min_steps=fc["scratch_min_steps"]) if fm == "scGPT"
                else P_.train_geneformer(model, [enc], len(vg), epochs=fc["scratch_epochs"], patience=fc["patience"], seed=seed, min_steps=fc["scratch_min_steps"]))
    elif regime == "pretrained_ft":
        lr = (2e-3 if fm == "scGPT" else 1e-3) * fc["ft_lr_scale"]
        hist = (P_.train_scgpt(model, [enc], epochs=fc["ft_epochs"], lr=lr, patience=fc["patience"], seed=seed, min_steps=fc["ft_min_steps"]) if fm == "scGPT"
                else P_.train_geneformer(model, [enc], len(vg), epochs=fc["ft_epochs"], lr=lr, patience=fc["patience"], seed=seed, min_steps=fc["ft_min_steps"]))
    model.eval()
    out, var = {}, {}
    tag = f"{fm}_{regime}"
    if fm == "scGPT":
        Af = A.extract_scgpt_attention(model, enc, "full", max_cells=ex["attn_max_cells"])
        sf = A.attention_scores(Af, tf_idx)
        pa, ps = PT.scgpt_perturbation(model, enc, tf_idx, ex["pert_max_cells"], ex["pert_masks"], ex["pert_mask_ratio"])
        out[f"{tag}_attn"] = sf[A.PRIMARY_ATTENTION]
        out[f"{tag}_pert"] = pa
        emb, attn_tensor = None, Af
        if not primary_only:
            Am = A.extract_scgpt_attention(model, enc, "masked", max_cells=ex["attn_max_cells"], n_masks=ex["pert_masks"])
            sm = A.attention_scores(Am, tf_idx)
            var.update({f"{tag}_attn@last": sf["q2k_last"], f"{tag}_attn@k2q": sf["k2q_mean"], f"{tag}_attn@sym": sf["sym_mean"],
                        f"{tag}_attn@masked": sm["q2k_mean"], f"{tag}_pert@signed": ps})
            emb = E.scgpt_gene_embeddings(model, enc)
    else:
        Ag = A.extract_geneformer_attention(model, enc, max_cells=ex["attn_max_cells"])
        sg = A.attention_scores(Ag, tf_idx)
        pg = PT.geneformer_perturbation(model, enc, tf_idx, ex["pert_max_cells"])
        out[f"{tag}_attn"] = sg[A.PRIMARY_ATTENTION]
        out[f"{tag}_pert"] = pg
        emb, attn_tensor = None, Ag
        if not primary_only:
            var.update({f"{tag}_attn@last": sg["q2k_last"], f"{tag}_attn@k2q": sg["k2q_mean"], f"{tag}_attn@sym": sg["sym_mean"]})
            emb = E.geneformer_gene_embeddings(model, enc)
    return out, var, emb, attn_tensor, (hist[-1][1] if hist else float("nan"))


def eval_dataset(args):
    """Worker: all methods on one data set.  Returns (metric rows, info)."""
    import torch
    torch.set_num_threads(1)
    name, cfg, root, regimes, methods_fm = args
    from .baselines import classical as C
    from .evaluation.metrics import edge_metrics, random_baseline_metrics
    P = paths(cfg, root)
    ds = load_ds(name, cfg, root)
    reg = load_registry(cfg, root)
    row = reg[reg.name == name].iloc[0]
    fold = int(row.rep) % cfg["data"]["replicates"]
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()
    t0 = time.time()
    X = ds.logX
    bc = cfg["baselines"]
    big = ds.n_genes > 150
    scores = C.run_baselines(X, tf_idx, methods=("pearson", "spearman", "mutual_info", "genie3", "grnboost2"), seed=cfg["seed"],
                             genie3_trees=bc["genie3_trees"] if not big else 100,
                             grnboost_estimators=bc["grnboost_estimators"] if not big else 200, n_jobs=1)
    scores.pop("random", None)
    variants, embs, info = {}, {}, {}
    if methods_fm:
        vs, vg = make_vocabs(cfg, root)
        enc = encode(ds, cfg, vs, vg)
        for fm in ("scGPT", "Geneformer"):
            for regime in regimes:
                try:
                    s, v, emb, att, vloss = _fm_scores(fm, regime, ds, enc, cfg, vs, vg, P, fold, cfg["extraction"])
                except FileNotFoundError:
                    continue
                scores.update(s)
                variants.update(v)
                info[f"{fm}_{regime}_val_loss"] = vloss
                if regime in ("pretrained", "random"):
                    embs[f"emb_{fm}_{regime}"] = emb
                if regime == "pretrained":
                    embs[f"attn_{fm}_{regime}"] = att.astype(np.float32)
    rows = []
    for m, S in {**scores, **variants}.items():
        rows.append(dict(dataset=name, family=ds.family, kind=ds.kind, group=row.group, rep=int(row.rep), method=m,
                         primary=("@" not in m), **edge_metrics(S, truth, mask)))
    rm = random_baseline_metrics(truth, mask, bc["random_draws"], cfg["seed"])
    rows.append(dict(dataset=name, family=ds.family, kind=ds.kind, group=row.group, rep=int(row.rep), method="random",
                     primary=True, **rm))
    np.savez_compressed(os.path.join(P["scores"], f"{name}.npz"), **{f"S|{k}": v for k, v in scores.items()},
                        **{f"V|{k}": v for k, v in variants.items()}, **embs)
    info.update(dataset=name, seconds=round(time.time() - t0, 1))
    return rows, info


def stage_main(cfg, root=ROOT, groups=("main",), regimes=None, tag="main", methods_fm=True):
    P = paths(cfg, root)
    reg = load_registry(cfg, root)
    regimes = regimes or cfg["regimes"]
    names = reg[reg.group.isin(groups)]["name"].tolist()
    tasks = [(n, cfg, root, regimes, methods_fm) for n in names]
    rows, infos = [], []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for (r, i) in ex.map(eval_dataset, tasks):
            rows += r
            infos.append(i)
            _log(f"{i['dataset']} done in {i['seconds']}s")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P["results"], f"metrics_{tag}.csv"), index=False)
    pd.DataFrame(infos).to_csv(os.path.join(P["results"], f"runinfo_{tag}.csv"), index=False)
    return df


# ================================================================================ stage: sweep
def stage_sweep(cfg, root=ROOT):
    """Data-size and dropout sweeps.  Methods: baselines + scratch / pretrained foundation models."""
    return stage_main(cfg, root, groups=("sweep",), regimes=["scratch", "pretrained"], tag="sweep")


# =============================================================================== stage: hybrid
CLASSICAL_PRIORS = ("pearson", "mutual_info", "genie3", "grnboost2")


def _build_graph(name, cfg, root, emb_regime="pretrained"):
    from .evaluation.metrics import rank_normalise
    from .hybrid import gnn
    P = paths(cfg, root)
    ds = load_ds(name, cfg, root)
    z = np.load(os.path.join(P["scores"], f"{name}.npz"))
    tf_idx, truth, mask = ds.tf_idx, ds.truth_matrix(), ds.candidate_mask()
    prior = [z[f"S|{m}"] for m in CLASSICAL_PRIORS]
    # optional foundation-model read-outs as additional edge features (hybrid.fm_edge_priors, e.g.
    # [scGPT_pretrained_attn, scGPT_pretrained_pert]); the random-embedding control uses the random-init read-outs
    fm_prior = [z[f"S|{m.replace('pretrained', emb_regime)}"] for m in cfg["hybrid"].get("fm_edge_priors") or []]
    edge = np.stack([rank_normalise(S, mask) for S in prior + fm_prior], -1)
    X = ds.logX
    stats = np.stack([X.mean(0), X.std(0), (ds.X == 0).mean(0)], 1)
    A = gnn.build_prior_graph(prior, tf_idx, ds.n_genes, k=cfg["hybrid"]["knn"])
    emb = np.concatenate([z[f"emb_{fm}_{emb_regime}"] for fm in ("scGPT", "Geneformer")], 1)
    return gnn.make_graph(np.concatenate([emb, stats], 1), A, edge, truth, mask, tf_idx), ds


def _hybrid_task(args):
    """One held-out data set: train on the other families of the same replicate index (same foundation-model fold)."""
    import torch
    torch.set_num_threads(1)
    name, group_names, cfg, root = args
    from .evaluation.metrics import edge_metrics
    from .hybrid import gnn
    P = paths(cfg, root)
    hc = cfg["hybrid"]
    reg = load_registry(cfg, root).set_index("name")
    pretrained = [_build_graph(n, cfg, root, "pretrained") for n in group_names]
    randomised = [_build_graph(n, cfg, root, "random") for n in group_names]
    h = group_names.index(name)
    v = (h + 1) % len(group_names)
    kw = dict(hidden=hc["hidden"], epochs=hc["epochs"], seeds=tuple(range(hc["seeds"])))
    mats = gnn.leave_family_out([g for g, _ in pretrained], h, v, **kw)
    ctrl = gnn.leave_family_out([g for g, _ in randomised], h, v, variants=("hybrid",), **kw)
    mats["hybrid_randomemb"] = ctrl["hybrid"]
    ds = pretrained[h][1]
    truth, mask = ds.truth_matrix(), ds.candidate_mask()
    np.savez_compressed(os.path.join(P["scores"], f"{name}_hybrid.npz"), **mats)
    return [dict(dataset=name, family=ds.family, kind=ds.kind, rep=int(reg.loc[name, "rep"]), method=f"gnn_{m}",
                 n_train_graphs=len(group_names) - 2, **edge_metrics(S, truth, mask)) for m, S in mats.items()]


def stage_hybrid(cfg, root=ROOT):
    P = paths(cfg, root)
    reg = load_registry(cfg, root)
    main = reg[reg.group == "main"]
    tasks = []
    for rep, grp in main.groupby("rep"):
        names = grp.sort_values("name")["name"].tolist()
        tasks += [(n, names, cfg, root) for n in names]
    rows = []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for r in ex.map(_hybrid_task, tasks):
            rows += r
            _log(f"hybrid {r[0]['dataset']} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P["results"], "metrics_hybrid.csv"), index=False)
    return df


# ================================================================================ stage: large
def stage_large(cfg, root=ROOT):
    """Scalability case study (SERGIO DS2, 400 genes): reduced budget, 'scratch' regime only."""
    import copy
    c = copy.deepcopy(cfg)
    c["extraction"].update(attn_max_cells=200, pert_max_cells=100, pert_masks=2)
    c["finetune"].update(scratch_min_steps=300, scratch_epochs=10)
    return stage_main(c, root, groups=("large",), regimes=["scratch"], tag="large")


# ============================================================================== stage: controls
def _controls_task(args):
    """Data-matched classical controls: the classical methods run on the very cells the pretrained models were
    pre-trained on (other replicates of the same network), i.e. with the same information the zero-shot
    foundation-model read-out has access to."""
    name, cfg, root = args
    from .baselines import classical as C
    from .evaluation.metrics import edge_metrics
    from .models.pretrain import pretraining_rows
    reg = load_registry(cfg, root)
    row = reg[reg.name == name].iloc[0]
    R = cfg["data"]["replicates"]
    fold = int(row.rep) % R
    others = reg[(reg.group == "main") & (reg.family == row.family) & (reg.rep % R != fold)]
    ds = load_ds(name, cfg, root)
    Xs, raw = [], []
    for _, o in others.iterrows():
        d = load_ds(o["name"], cfg, root)
        r = pretraining_rows(d.n_cells, cfg["pretrain"]["max_cells_per_dataset"])
        Xs.append(d.logX[r])
    X = np.concatenate(Xs, 0)
    big = ds.n_genes > 150
    sc = C.run_baselines(X, ds.tf_idx, methods=("pearson", "spearman", "genie3"), seed=cfg["seed"],
                         genie3_trees=cfg["baselines"]["genie3_trees"] if not big else 100, n_jobs=1)
    truth, mask = ds.truth_matrix(), ds.candidate_mask()
    return [dict(dataset=name, family=ds.family, kind=ds.kind, group=row.group, rep=int(row.rep), method=f"{m}_pooled", primary=False,
                 n_cells_used=len(X), **edge_metrics(S, truth, mask)) for m, S in sc.items() if m != "random"]


def stage_controls(cfg, root=ROOT):
    P = paths(cfg, root)
    reg = load_registry(cfg, root)
    names = reg[reg.group == "main"]["name"].tolist()
    rows = []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for r in ex.map(_controls_task, [(n, cfg, root) for n in names]):
            rows += r
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P["results"], "metrics_controls.csv"), index=False)
    return df


# ====================================================================== stage: random-init controls
def _random_ctl_task(args):
    """Untrained transformers with several different initialisations: the proper chance level of the FM read-outs
    (a single shared initialisation would give correlated 'random' results for replicates of the same network)."""
    import torch
    torch.set_num_threads(1)
    name, cfg, root, n_seeds = args
    from .evaluation.metrics import edge_metrics
    P = paths(cfg, root)
    ds = load_ds(name, cfg, root)
    reg = load_registry(cfg, root)
    row = reg[reg.name == name].iloc[0]
    vs, vg = make_vocabs(cfg, root)
    enc = encode(ds, cfg, vs, vg)
    truth, mask = ds.truth_matrix(), ds.candidate_mask()
    if ds.n_genes > 150:
        n_seeds = min(n_seeds, 2)
    acc = {}
    for fm in ("scGPT", "Geneformer"):
        for seed in range(1, n_seeds + 1):
            s, _, _, _, _ = _fm_scores(fm, "random", ds, enc, cfg, vs, vg, P, 0, cfg["extraction"], init_seed=1000 + seed, primary_only=True)
            for m, S in s.items():
                acc.setdefault(m, []).append(edge_metrics(S, truth, mask))
    rows = []
    for m, lst in acc.items():
        rows.append(dict(dataset=name, family=ds.family, kind=ds.kind, group=row.group, rep=int(row.rep), method=m, primary=True,
                         n_init_seeds=len(lst), **{k: float(np.nanmean([r[k] for r in lst])) for k in lst[0]}))
    return rows


def stage_random_controls(cfg, root=ROOT, n_seeds=5):
    P = paths(cfg, root)
    reg = load_registry(cfg, root)
    names = reg[reg.group == "main"]["name"].tolist()
    rows = []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for r in ex.map(_random_ctl_task, [(n, cfg, root, n_seeds) for n in names]):
            rows += r
            _log(f"random-init control {r[0]['dataset']} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P["results"], "metrics_random_init.csv"), index=False)
    return df


# ================================================================================ stage: rescore
def stage_rescore(cfg, root=ROOT):
    """Recompute every metric table from the saved score matrices (no model is re-run) and add the trivial
    node-level predictors.  Needed whenever metrics are added or changed."""
    from .baselines.classical import trivial_predictors
    from .evaluation.metrics import edge_metrics, random_baseline_metrics
    P = paths(cfg, root)
    reg = load_registry(cfg, root)
    for tag, group in (("main", "main"), ("sweep", "sweep"), ("large", "large")):
        sub = reg[reg.group == group]
        rows = []
        for _, r in sub.iterrows():
            f = os.path.join(P["scores"], f"{r['name']}.npz")
            if not os.path.exists(f):
                continue
            ds = load_ds(r["name"], cfg, root)
            z = np.load(f)
            truth, mask = ds.truth_matrix(), ds.candidate_mask()
            scores = {k[2:]: z[k] for k in z.files if k.startswith("S|")}
            variants = {k[2:]: z[k] for k in z.files if k.startswith("V|")}
            scores.update(trivial_predictors(ds.logX, ds.tf_idx))
            base = dict(dataset=r["name"], family=ds.family, kind=ds.kind, group=group, rep=int(r.rep))
            for m, S in scores.items():
                rows.append(dict(**base, method=m, primary=True, **edge_metrics(S, truth, mask)))
            for m, S in variants.items():
                rows.append(dict(**base, method=m, primary=False, **edge_metrics(S, truth, mask)))
            rows.append(dict(**base, method="random", primary=True, **random_baseline_metrics(truth, mask, cfg["baselines"]["random_draws"], cfg["seed"])))
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(P["results"], f"metrics_{tag}.csv"), index=False)
            _log(f"rescored {tag}: {len(rows)} rows")
    hy = []
    for _, r in reg[reg.group == "main"].iterrows():
        f = os.path.join(P["scores"], f"{r['name']}_hybrid.npz")
        if os.path.exists(f):
            ds = load_ds(r["name"], cfg, root)
            z = np.load(f)
            truth, mask = ds.truth_matrix(), ds.candidate_mask()
            hy += [dict(dataset=r["name"], family=ds.family, kind=ds.kind, rep=int(r.rep), method=f"gnn_{k}", **edge_metrics(z[k], truth, mask)) for k in z.files]
    if hy:
        pd.DataFrame(hy).to_csv(os.path.join(P["results"], "metrics_hybrid.csv"), index=False)
