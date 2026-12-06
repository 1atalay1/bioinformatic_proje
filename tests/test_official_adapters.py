"""The real checkpoints cannot be downloaded offline; these tests run the adapters on architecture-compatible mocks."""
import json
import os
import pickle

import numpy as np
import torch

from grnfm.data import datasets as D
from grnfm.models import official
from grnfm.models.scgpt_model import ScGPT, load_official_scgpt


def _mock_scgpt_dir(tmp, genes, use_bn=False):
    vocab = {"<pad>": 0, "<cls>": 1, **{g: i + 2 for i, g in enumerate(genes)}}
    torch.manual_seed(0)
    m = ScGPT(len(vocab), d_model=32, nhead=4, d_hid=64, nlayers=2, use_bn=use_bn)
    sd = {k: v for k, v in m.state_dict().items()}
    # emulate the torch.nn.TransformerEncoderLayer key naming of non-flash checkpoints for layer 1
    sd["transformer_encoder.layers.1.self_attn.in_proj_weight"] = sd.pop("transformer_encoder.layers.1.self_attn.Wqkv.weight")
    sd["transformer_encoder.layers.1.self_attn.in_proj_bias"] = sd.pop("transformer_encoder.layers.1.self_attn.Wqkv.bias")
    torch.save(sd, os.path.join(tmp, "best_model.pt"))
    json.dump(vocab, open(os.path.join(tmp, "vocab.json"), "w"))
    json.dump(dict(embsize=32, nheads=4, d_hid=64, nlayers=2, dropout=0.2, n_bins=51), open(os.path.join(tmp, "args.json"), "w"))
    return m


def test_official_scgpt_loader_roundtrip(tmp_path):
    genes = [f"GENE{i}" for i in range(8)]
    ref = _mock_scgpt_dir(str(tmp_path), genes)
    model, vocab, n_bins, missing = load_official_scgpt(str(tmp_path))
    assert not missing and model.bn is None and n_bins == 51
    for k, v in ref.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k


def test_run_official_scgpt_on_mock(tmp_path):
    ds = D.build_boolode("LI", 0, 120)
    syms = {g: f"SYM{i}" for i, g in enumerate(ds.genes)}
    ds.genes = [syms[g] for g in ds.genes]
    ds.tfs = [syms[t] for t in ds.tfs]
    ds.truth = ds.truth.assign(Gene1=ds.truth.Gene1.map(syms), Gene2=ds.truth.Gene2.map(syms))
    _mock_scgpt_dir(str(tmp_path), ds.genes[:-1])                 # one gene is out of vocabulary -> dropped
    ex = dict(attn_max_cells=40, pert_max_cells=30, pert_masks=2, pert_mask_ratio=0.4)
    sub, scores, info = official.run_official_scgpt(ds, str(tmp_path), ex)
    assert sub.n_genes == ds.n_genes - 1 and info["genes_kept"] == ds.n_genes - 1
    for S in scores.values():
        assert S.shape == (len(sub.tfs), sub.n_genes) and np.isfinite(S).all()


def test_run_official_geneformer_on_mock(tmp_path):
    from grnfm.models.geneformer_model import make_mini_geneformer
    ds = D.build_boolode("LI", 0, 80)
    ens = {g: f"ENSG{i:05d}" for i, g in enumerate(ds.genes)}
    tok = {e: i + 2 for i, e in enumerate(ens.values())}
    med = {e: 1.0 for e in ens.values()}
    pickle.dump(tok, open(tmp_path / "tok.pkl", "wb"))
    pickle.dump(med, open(tmp_path / "med.pkl", "wb"))
    pickle.dump(ens, open(tmp_path / "name.pkl", "wb"))
    make_mini_geneformer(len(tok) + 2, 32, 2, 4, 64, 64).save_pretrained(str(tmp_path / "gf"))
    ex = dict(attn_max_cells=30, pert_max_cells=20)
    sub, scores, info = official.run_official_geneformer(ds, str(tmp_path / "gf"), str(tmp_path / "tok.pkl"), str(tmp_path / "med.pkl"),
                                                         str(tmp_path / "name.pkl"), ex, max_len=64)
    assert info["genes_kept"] == ds.n_genes
    for S in scores.values():
        assert S.shape == (len(sub.tfs), sub.n_genes) and np.isfinite(S).all()


# ------------------------------------------------------------------ tokenizer / read-outs for released checkpoints
def _mock_gf_dicts(tmp, symbols, special=False):
    ens = {s: f"ENSG{i:05d}" for i, s in enumerate(symbols)}
    tok = {"<pad>": 0, "<mask>": 1, **({"<cls>": 2, "<eos>": 3} if special else {})}
    off = len(tok)
    tok.update({e: i + off for i, e in enumerate(ens.values())})
    med = {e: 1.0 + 0.1 * i for i, e in enumerate(ens.values())}
    paths = [os.path.join(tmp, f) for f in ("tok.pkl", "med.pkl", "name.pkl")]
    for p, obj in zip(paths, (tok, med, ens)):
        pickle.dump(obj, open(p, "wb"))
    return paths, tok


def test_tokenizer_mouse_symbols_orthologs_context_and_special_tokens(tmp_path):
    from grnfm.models.geneformer_model import CONTEXT_POS, SPECIAL_POS, GeneformerTokenizer
    paths, tok = _mock_gf_dicts(str(tmp_path), ["SOX2", "TP53", "GAPDH", "NANOG"], special=True)
    tk = GeneformerTokenizer(*paths, max_len=16, ortholog_map={"Trp53": "TP53"})
    assert tk.special and tk.ensembl("Sox2") == "ENSG00000" and tk.ensembl("Trp53") == "ENSG00001"
    assert tk.ensembl("ENSG00002") == "ENSG00002" and tk.ensembl("Unknown1") is None
    genes = ["Sox2", "Trp53", "Gapdh", "Nanog", "Unknown1"]
    X = np.array([[5.0, 0.0, 50.0, 1.0, 9.0], [0.0, 2.0, 30.0, 0.0, 9.0]])
    seqs, poss, keep = tk.encode_with_positions(X, genes, panel=["Trp53", "Sox2", "Unknown1"])
    assert keep == [0, 1]                                         # Unknown1 is not in the model's vocabulary
    assert seqs[0][0] == tok["<cls>"] and seqs[0][-1] == tok["<eos>"]
    assert poss[0][0] == SPECIAL_POS and poss[0][-1] == SPECIAL_POS
    body = poss[0][1:-1]                                           # cell 0: GAPDH > SOX2 > NANOG (Trp53 not expressed)
    assert list(body) == [CONTEXT_POS, 1, CONTEXT_POS] and list(poss[1][1:-1]) == [CONTEXT_POS, 0]
    # V1 behaviour (no special tokens, panel = all genes) is unchanged: positions index the kept genes
    tk1 = GeneformerTokenizer(*paths, max_len=16, special_tokens=False)
    s1, p1, k1 = tk1.encode_with_positions(X, genes)
    assert k1 == [0, 2, 3] and all((p >= 0).all() for p in p1) and list(p1[0]) == [1, 0, 2]


def test_tokenizer_genes_sharing_one_ensembl_id(tmp_path):
    """Two mouse genes mapping to one human gene (``Tp53`` upper-cased, ``Trp53`` via the ortholog table): the panel
    gene keeps the token even when the other gene comes first in the transcriptome, and of two panel genes only the
    first is kept - exactly the genes the common panel (geneformer_known) keeps, so no panel gene goes missing."""
    from grnfm.models.geneformer_model import CONTEXT_POS, GeneformerTokenizer
    paths, tok = _mock_gf_dicts(str(tmp_path), ["SOX2", "TP53", "GAPDH"])
    om = {"Trp53": "TP53"}
    tk = GeneformerTokenizer(*paths, max_len=16, special_tokens=False, ortholog_map=om)
    genes = ["Tp53", "Sox2", "Trp53", "Gapdh"]
    assert tk.ensembl("Tp53") == tk.ensembl("Trp53") == "ENSG00001"
    X = np.array([[100.0, 5.0, 0.0, 50.0], [100.0, 5.0, 7.0, 50.0]])
    seqs, poss, keep = tk.encode_with_positions(X, genes, panel=["Sox2", "Trp53"])
    assert keep == [0, 1] == official.geneformer_known(*paths, ["Sox2", "Trp53"], om)
    assert list(poss[0]) == [CONTEXT_POS, 0]               # cell 0: GAPDH > SOX2; TP53 = Trp53's column = 0 -> absent
    assert tok["ENSG00001"] in seqs[1] and 1 in poss[1]     # cell 1: Trp53 expressed -> its token, at panel position 1
    panel = ["Trp53", "Tp53", "Sox2"]
    assert tk.encode_with_positions(X, genes, panel=panel)[2] == official.geneformer_known(*paths, panel, om) == [0, 2]


def _gf_enc_with_context(li, tmp_path):
    """Geneformer encoding of ``li`` whose cells also carry context tokens (-1) and <cls>/<eos> (-2)."""
    from grnfm.models.geneformer_model import GeneformerTokenizer
    from grnfm.models.pretrain import EncodedDataset
    ctx = [f"CTX{i}" for i in range(4)]
    paths, _ = _mock_gf_dicts(str(tmp_path), list(li.genes) + ctx, special=True)
    tk = GeneformerTokenizer(*paths, max_len=64)
    rng = np.random.default_rng(0)
    X = np.concatenate([li.X, rng.poisson(3.0, size=(li.n_cells, len(ctx)))], 1)
    seqs, poss, keep = tk.encode_with_positions(X, list(li.genes) + ctx, panel=li.genes)
    assert keep == list(range(li.n_genes))
    assert all((p == -1).any() and p[0] == -2 and p[-1] == -2 for p in poss)
    return EncodedDataset(li.name, li.family, li.genes, np.zeros(li.n_genes, int), seqs=seqs, gf_pos=poss)


def test_geneformer_readouts_skip_context_and_special_tokens(li, tmp_path):
    from grnfm.grn import attention as A, embeddings as E, perturbation as PT
    from grnfm.models.geneformer_model import make_mini_geneformer
    enc = _gf_enc_with_context(li, tmp_path)
    g = make_mini_geneformer(li.n_genes + 8, 32, 2, 4, 64, 64).eval()
    Ag = A.extract_geneformer_attention(g, enc, max_cells=40)
    assert Ag.shape == (2, 4, li.n_genes, li.n_genes) and np.isfinite(Ag).all()
    assert (Ag.sum((0, 1)) > 0).all()                       # every panel pair was seen (context dropped, not panel)
    for null in ("none", "position_matched"):
        S = PT.geneformer_perturbation(g, enc, li.tf_idx, max_cells=30, null=null)
        assert S.shape == (len(li.tf_idx), li.n_genes) and np.isfinite(S).all()
    emb = E.geneformer_gene_embeddings(g, enc, max_cells=30, layer=-2)
    assert emb.shape == (li.n_genes, 32) and np.isfinite(emb).all()


def test_position_matched_null_cancels_a_purely_positional_model(li):
    """With token identity switched off the deletion shift is pure position artefact: raw > 0, corrected == 0."""
    from grnfm.grn import perturbation as PT
    from grnfm.models import pretrain as P
    vs, vg = P.build_vocab([li])
    enc = P.encode_dataset(li, vs, vg)
    g = P.new_geneformer(vg, seed=0).eval()
    g.bert.embeddings.word_embeddings.weight.data.zero_()
    raw = PT.geneformer_perturbation(g, enc, li.tf_idx, max_cells=60)
    cor = PT.geneformer_perturbation(g, enc, li.tf_idx, max_cells=60, null="position_matched")
    assert raw.max() > 1e-4 and np.abs(cor).max() < 1e-6


def test_readouts_do_not_depend_on_batch_size_and_tf_rows(li):
    from grnfm.grn import attention as A, embeddings as E, perturbation as PT
    from grnfm.models import pretrain as P
    vs, vg = P.build_vocab([li])
    enc = P.encode_dataset(li, vs, vg)
    m = P.new_scgpt(vs, seed=0).eval()
    a1 = A.extract_scgpt_attention(m, enc, "full", max_cells=50)
    a2 = A.extract_scgpt_attention(m, enc, "full", max_cells=50, batch_size=7)
    assert np.allclose(a1, a2, atol=1e-12)
    full, _ = PT.scgpt_perturbation(m, enc, li.tf_idx, max_cells=40, n_masks=2)
    part, _ = PT.scgpt_perturbation(m, enc, li.tf_idx, max_cells=40, n_masks=2, tf_rows=[0, 2])
    assert np.array_equal(part[[0, 2]], full[[0, 2]]) and not part[1].any()
    g = P.new_geneformer(vg, seed=0).eval()
    e1 = E.geneformer_gene_embeddings(g, enc, max_cells=50)
    e2 = E.geneformer_gene_embeddings(g, enc, max_cells=50, batch_size=9)
    assert np.allclose(e1, e2, atol=1e-5)


def test_run_official_fm_script_end_to_end(tmp_path):
    """Mock BEELINE archive + mock scGPT + mock Geneformer (V2-style special tokens): common panel, all outputs."""
    import subprocess
    import sys
    import pandas as pd
    from grnfm.models.geneformer_model import make_mini_geneformer
    from test_real_data import GENES, TFS, make_mock_beeline
    root = make_mock_beeline(str(tmp_path / "beeline"))
    allg = TFS + GENES + ["ZERO1"]
    sd = tmp_path / "scgpt"
    sd.mkdir()
    _mock_scgpt_dir(str(sd), [g for g in allg if g != "G5"])              # scGPT does not know G5
    paths, tok = _mock_gf_dicts(str(tmp_path), [g for g in allg if g != "G7"], special=True)   # Geneformer: no G7
    make_mini_geneformer(len(tok), 32, 2, 4, 64, 64).save_pretrained(str(tmp_path / "gf"))
    out = tmp_path / "out"
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "run_official_fm.py")
    cmd = [sys.executable, script, "--beeline-root", root, "--dataset", "hHep", "--network", "STRING", "--n-top-genes", "10",
           "--scgpt-dir", str(sd), "--geneformer-dir", str(tmp_path / "gf"), "--gf-token-dict", paths[0],
           "--gf-median-dict", paths[1], "--gf-name-id-dict", paths[2], "--random-init-control", "--device", "cpu",
           "--attn-cells", "40", "--pert-cells", "30", "--pert-masks", "2", "--genie3-trees", "20", "--n-jobs", "1",
           "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    name = "hHep_STRING_10"
    df = pd.read_csv(out / f"{name}_metrics.csv")
    want = {"scGPT_official_attn", "scGPT_official_pert", "scGPT_official_randinit_attn", "Geneformer_official_attn",
            "Geneformer_official_pert", "Geneformer_official_randinit_pert", "genie3", "pearson", "tf_expression", "random"}
    assert want <= set(df.method) and df.auroc.notna().all()
    z = np.load(out / "scores" / f"{name}.npz")
    genes = list(z["genes"])
    assert "G5" not in genes and "G7" not in genes and len(genes) == 12          # 14 selected genes - G5 - G7
    assert z["emb_scGPT_official"].shape == (12, 32) and z["emb_Geneformer_official"].shape == (12, 32)
    back = D.load_dataset(str(out / "datasets" / name))
    assert back.genes == genes and z["S|genie3"].shape == back.truth_matrix().shape


def _fake_official_results(out, families=("dA", "dB", "dC", "dD"), net="STRING", n_genes=30, n_tf=6, seed=0):
    """What run_official_fm.py leaves behind (metrics, scores with embeddings, saved data sets) for a few data sets
    of one reference network; the classical scores and the released embeddings carry signal, the untrained ones not."""
    import pandas as pd
    from grnfm.evaluation.metrics import edge_metrics
    rng = np.random.default_rng(seed)
    for f in families:
        genes = [f"{f}g{i}" for i in range(n_genes)]
        tfs = genes[:n_tf]
        X = rng.gamma(2.0, 1.0, size=(80, n_genes))
        truth = rng.random((n_tf, n_genes)) < 0.15
        for a in range(n_tf):
            truth[a, a] = False
        edges = pd.DataFrame([(tfs[a], genes[j], "+") for a, j in zip(*np.nonzero(truth))], columns=["Gene1", "Gene2", "Type"])
        ds = D.GRNDataset(f"{f}_{net}_{n_genes}", f, "real", genes, X, tfs, edges, None, "none", {})
        D.save_dataset(ds, str(out / "datasets"))
        T = ds.truth_matrix().astype(float)
        sc = {m: T * s + rng.random(T.shape) for m, s in (("pearson", 0.6), ("mutual_info", 0.4), ("genie3", 0.8),
                                                         ("grnboost2", 0.5), ("scGPT_official_attn", 0.7))}
        hub = T.sum(0)                                                    # target in-degree, seen by the embeddings
        emb = {"emb_scGPT_official": np.c_[hub, rng.normal(size=(n_genes, 7))],
               "emb_Geneformer_official": rng.normal(size=(n_genes, 4)),
               "emb_scGPT_official_randinit": rng.normal(size=(n_genes, 8)),
               "emb_Geneformer_official_randinit": rng.normal(size=(n_genes, 4))}
        (out / "scores").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "scores" / f"{ds.name}.npz", **{f"S|{k}": v for k, v in sc.items()}, **emb,
                            genes=np.array(genes), tfs=np.array(tfs))
        rows = [dict(dataset=ds.name, family=f, kind="real", method=m, n_genes=n_genes,
                     **edge_metrics(S, ds.truth_matrix(), ds.candidate_mask())) for m, S in sc.items()]
        pd.DataFrame(rows).to_csv(out / f"{ds.name}_metrics.csv", index=False)


def test_hybrid_gnn_on_the_real_runs(tmp_path):
    """run_official_gnn.py: leave-one-data-set-out per network, every variant scored on the held-out data set, and
    analyze_official.py reports it in its own section without changing the main tables."""
    import subprocess
    import sys
    import pandas as pd
    out = tmp_path / "res"
    _fake_official_results(out)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, os.path.join(here, "scripts", "run_official_gnn.py"), "--results", str(out),
                        "--device", "cpu", "--epochs", "30", "--seeds", "1", "--train-pairs", "100"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "ChIP-seq: 0 data sets" in r.stdout                           # networks without runs are skipped
    files = sorted((out / "hybrid").glob("*_metrics.csv"))
    assert [f.name for f in files] == [f"d{c}_STRING_30_metrics.csv" for c in "ABCD"]
    g = pd.concat(pd.read_csv(f) for f in files)
    gnn_methods = {"gnn_hybrid", "gnn_prior_only", "gnn_fm_only", "gnn_gnn_graph_only", "gnn_hybrid_randomemb"}
    refs = {"genie3@gnn_pairs", "scGPT_official_attn@gnn_pairs", "pearson@gnn_pairs"}
    assert set(g.method) == gnn_methods | refs                               # references on the same test pairs
    assert (g.n_train_datasets == 2).all() and g.auroc.between(0, 1).all() and (g.gene_folds == 3).all()
    assert (g.groupby("dataset").n_eval_pairs.nunique() == 1).all()           # every method scored on the same pairs
    assert (g.n_eval_pairs < 6 * 30 - 6).all()                               # same-fold pairs only (~1/3 of 174)
    assert (g.shared_pos_frac == 0).all()                                    # gene names differ between data sets
    assert g[g.method == "gnn_prior_only"].auroc.mean() > 0.6                # the classical priors carry the signal
    for f, row in g.groupby("dataset").early_stopping_dataset.first().items():
        assert row != f
    r = subprocess.run([sys.executable, os.path.join(here, "scripts", "analyze_official.py"), "--results", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = (out / "analysis" / "REPORT_official.txt").read_text(encoding="utf-8")
    assert "7. HYBRID GNN" in rep and "gene-disjoint with 3 folds" in rep and "GNN prior only" in rep
    assert "GENIE3 [GNN test pairs]" in rep and "AUROC by network" in rep
    main = pd.read_csv(out / "analysis" / "summary_auroc.csv").method
    assert main.str.startswith("gnn_").sum() == 0 and main.str.endswith("@gnn_pairs").sum() == 0
    assert set(pd.read_csv(out / "analysis" / "hybrid_summary.csv").method) >= {"gnn_hybrid", "genie3@gnn_pairs"}


def _fake_shared_network(out, families=("dA", "dB", "dC", "dD"), n_genes=60, n_tf=12):
    """Data sets of one network type that share the genes and ONE reference network with a few hub targets (like STRING
    across the data sets of a species).  Classical scores are noise and the embeddings only identify the gene (the
    same random vector in every data set): nothing about a pair can be inferred, only memorised."""
    import pandas as pd
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(n_genes)]
    tfs = genes[:n_tf]
    p_hub = np.where(np.arange(n_genes) % 5 == 0, 0.7, 0.03)                 # every 5th gene is a hub target
    truth = rng.random((n_tf, n_genes)) < p_hub[None, :]
    for a in range(n_tf):
        truth[a, a] = False
    edges = pd.DataFrame([(tfs[a], genes[j], "+") for a, j in zip(*np.nonzero(truth))], columns=["Gene1", "Gene2", "Type"])
    gene_id = rng.normal(size=(n_genes, 8))
    for f in families:
        ds = D.GRNDataset(f"{f}_STRING_{n_genes}", f, "real", genes, rng.gamma(2.0, 1.0, size=(80, n_genes)), tfs,
                          edges, None, "none", {})
        D.save_dataset(ds, str(out / "datasets"))
        sc = {m: rng.random((n_tf, n_genes)) for m in ("pearson", "mutual_info", "genie3", "grnboost2")}
        emb = {"emb_scGPT_official": gene_id, "emb_Geneformer_official": gene_id[:, :4],
               "emb_scGPT_official_randinit": gene_id[:, 4:], "emb_Geneformer_official_randinit": gene_id[:, :2]}
        (out / "scores").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "scores" / f"{ds.name}.npz", **{f"S|{k}": v for k, v in sc.items()}, **emb,
                            genes=np.array(genes), tfs=np.array(tfs))
        pd.DataFrame([dict(dataset=ds.name, method="genie3", auroc=0.5)]).to_csv(out / f"{ds.name}_metrics.csv", index=False)


def test_gene_disjoint_gnn_does_not_memorise_shared_labels(tmp_path):
    """The reason for the gene-disjoint protocol: with shared reference networks, holding out a data set alone lets the
    GNN memorise gene identities (high AUROC from no information); with gene folds it is back at chance."""
    import shutil
    import subprocess
    import sys
    import pandas as pd
    out = tmp_path / "res"
    _fake_shared_network(out)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    auroc = {}
    for k in (1, 3):
        r = subprocess.run([sys.executable, os.path.join(here, "scripts", "run_official_gnn.py"), "--results", str(out),
                            "--networks", "STRING", "--device", "cpu", "--gene-folds", str(k), "--epochs", "80",
                            "--seeds", "1", "--train-pairs", "0"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        g = pd.concat(pd.read_csv(f) for f in (out / "hybrid").glob("*_metrics.csv"))
        assert (g.shared_pos_frac == 1).all()                                # every reference edge is shared
        auroc[k] = g[g.method == "gnn_fm_only"].auroc.mean()
        shutil.rmtree(out / "hybrid")
    assert auroc[1] > 0.75, auroc                                            # memorised
    assert auroc[3] < 0.65, auroc                                            # nothing to infer -> chance


def test_analyze_official_end_to_end(tmp_path):
    """Two mock runs of run_official_fm.py -> analyze_official.py: report, tables, figures and explorer."""
    import subprocess
    import sys
    import pandas as pd
    from grnfm.models.geneformer_model import make_mini_geneformer
    from test_real_data import GENES, TFS, make_mock_beeline
    root = make_mock_beeline(str(tmp_path / "beeline"))
    allg = TFS + GENES + ["ZERO1"]
    sd = tmp_path / "scgpt"
    sd.mkdir()
    _mock_scgpt_dir(str(sd), allg)
    paths, tok = _mock_gf_dicts(str(tmp_path), allg)
    make_mini_geneformer(len(tok), 32, 2, 4, 64, 64).save_pretrained(str(tmp_path / "gf"))
    out = tmp_path / "out"
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for ds_name, net in (("hHep", "STRING"), ("hESC", "ChIP-seq")):
        cmd = [sys.executable, os.path.join(here, "scripts", "run_official_fm.py"), "--beeline-root", root,
               "--dataset", ds_name, "--network", net, "--n-top-genes", "10", "--scgpt-dir", str(sd),
               "--geneformer-dir", str(tmp_path / "gf"), "--gf-token-dict", paths[0], "--gf-median-dict", paths[1],
               "--gf-name-id-dict", paths[2], "--random-init-control", "--device", "cpu", "--attn-cells", "30",
               "--pert-cells", "20", "--pert-masks", "2", "--genie3-trees", "10", "--n-jobs", "1", "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    r = subprocess.run([sys.executable, os.path.join(here, "scripts", "analyze_official.py"), "--results", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    an = out / "analysis"
    rep = (an / "REPORT_official.txt").read_text(encoding="utf-8")
    assert "scGPT attention (released weights)" in rep and "(untrained copy)" in rep and "-mini" not in rep
    allm = pd.read_csv(an / "metrics_official_all.csv")
    assert set(allm.dataset) == {"hHep_STRING_10", "hESC_ChIP-seq_10"} and set(allm.network) == {"STRING", "ChIP-seq"}
    pr = pd.read_csv(an / "released_vs_controls.csv")
    assert {"scGPT_official_randinit_attn", "genie3", "random"} <= set(pr.b)
    for f in ("real_auroc_summary.png", "real_heatmap_auroc.png", "real_released_vs_untrained_auroc.png"):
        assert (an / "figures" / f).stat().st_size > 1000, f
    html = (an / "interactive_network_real.html").read_text(encoding="utf-8")
    assert '"hideMissed":true' in html and '"ntruth":' in html and "hESC_ChIP-seq_10" in html
    top = pd.read_csv(an / "top_edges.csv")
    assert top.groupby(["dataset", "method"]).size().max() <= 20 and top.in_reference.dtype == bool


def test_networks_scored_together_equal_separate_runs_and_resume_from_cache(tmp_path):
    """--networks runs the models once on the union of regulators: per-network scores and metrics must equal separate
    runs, also when the networks have different regulators; a restarted run reuses the cached steps."""
    import subprocess
    import sys
    import pandas as pd
    from grnfm.models.geneformer_model import make_mini_geneformer
    from test_real_data import GENES, TFS, make_mock_beeline
    root = make_mock_beeline(str(tmp_path / "beeline"))
    # STRING gets other regulators than ChIP-seq, incl. a non-TF gene (BEELINE's edge universe allows that)
    pd.DataFrame([("TF3", "G4"), ("TF3", "G6"), ("TF4", "G2"), ("G3", "G8"), ("TF1", "G9")],
                 columns=["Gene1", "Gene2"]).to_csv(os.path.join(root, "Networks", "human", "STRING-network.csv"), index=False)
    allg = TFS + GENES + ["ZERO1"]
    sd = tmp_path / "scgpt"
    sd.mkdir()
    _mock_scgpt_dir(str(sd), allg)
    paths, tok = _mock_gf_dicts(str(tmp_path), allg)
    make_mini_geneformer(len(tok), 32, 2, 4, 64, 64).save_pretrained(str(tmp_path / "gf"))
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "run_official_fm.py")

    def run(out, *nets, extra=()):
        cmd = [sys.executable, script, "--beeline-root", root, "--dataset", "hESC", "--n-top-genes", "10",
               "--scgpt-dir", str(sd), "--geneformer-dir", str(tmp_path / "gf"), "--gf-token-dict", paths[0],
               "--gf-median-dict", paths[1], "--gf-name-id-dict", paths[2], "--device", "cpu", "--attn-cells", "30",
               "--pert-cells", "20", "--pert-masks", "2", "--genie3-trees", "10", "--n-jobs", "1", "--out", str(out),
               *(["--networks", *nets] if len(nets) > 1 else ["--network", nets[0]]), *extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout

    sep, tog = tmp_path / "separate", tmp_path / "together"
    run(sep, "ChIP-seq")
    run(sep, "STRING")
    log = run(tog, "ChIP-seq", "STRING", extra=["--skip-existing"])
    assert "models are run once for 2 networks" in log
    for name in ("hESC_ChIP-seq_10", "hESC_STRING_10"):
        a, b = np.load(sep / "scores" / f"{name}.npz"), np.load(tog / "scores" / f"{name}.npz")
        assert list(a["tfs"]) == list(b["tfs"]) and sorted(a.files) == sorted(b.files)
        for k in a.files:
            if a[k].dtype.kind == "f":
                assert np.allclose(a[k], b[k], atol=1e-5), (name, k)
        ma = pd.read_csv(sep / f"{name}_metrics.csv").set_index("method").auroc
        mb = pd.read_csv(tog / f"{name}_metrics.csv").set_index("method").auroc
        assert np.allclose(ma, mb.loc[ma.index], atol=1e-6, equal_nan=True), name
    tfs_c, tfs_s = (list(np.load(tog / "scores" / f"{n}.npz")["tfs"]) for n in ("hESC_ChIP-seq_10", "hESC_STRING_10"))
    assert tfs_c != tfs_s and "G3" in tfs_s                         # the networks really have different regulators
    # finished: a repeated call does nothing; interrupted after the model steps: they come from the cache
    assert "all done before, skipped" in run(tog, "ChIP-seq", "STRING", extra=["--skip-existing"])
    before = pd.read_csv(tog / "hESC_STRING_10_metrics.csv")
    os.remove(tog / "hESC_STRING_10_metrics.csv")
    log = run(tog, "ChIP-seq", "STRING", extra=["--skip-existing", "--batch-size", "3"])   # e.g. a larger GPU
    assert "scGPT: loaded from cache" in log and "Geneformer: loaded from cache" in log
    assert np.allclose(before.auroc, pd.read_csv(tog / "hESC_STRING_10_metrics.csv").auroc, equal_nan=True)
