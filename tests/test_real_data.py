"""Real-BEELINE loader on a miniature archive with the exact layout / file names of the Zenodo release."""
import os

import numpy as np
import pandas as pd
import pytest

from grnfm.data import datasets as D
from grnfm.data.preprocess import to_linear

TFS = [f"TF{i}" for i in range(1, 7)]
GENES = [f"G{i}" for i in range(1, 25)]


def make_mock_beeline(root, n_cells=120, seed=0, mouse=False, tfs_in_networks=False, expr_upper=False):
    """Layout of the Zenodo archives unpacked into ``root``: BEELINE-data/inputs/scRNA-Seq/<set>/ (one level deeper)
    and, from BEELINE-Networks.zip, Networks/{human,mouse}/*.csv plus {human,mouse}-tfs.csv and README.txt at the top
    level (next to Networks/, not inside it).  ``expr_upper``: the expression data spell genes in upper case while
    the TF list and networks do not (mouse ``Tf1`` vs ``TF1``)."""
    rng = np.random.default_rng(seed)
    sets = ["mHSC-E"] if mouse else ["hHep", "hESC"]
    genes = ([g.capitalize() for g in TFS + GENES] if mouse else TFS + GENES) + ["ZERO1"]
    sp = "mouse" if mouse else "human"
    for s in sets:
        d = os.path.join(root, "BEELINE-data", "inputs", "scRNA-Seq", s)
        os.makedirs(d, exist_ok=True)
        counts = rng.poisson(rng.gamma(2.0, 3.0, size=(len(genes), 1)), size=(len(genes), n_cells)).astype(float)
        counts[-1] = 0
        names = [g.upper() for g in genes] if expr_upper else genes
        expr = pd.DataFrame(np.log2(counts + 1), index=names, columns=[f"cell{i}" for i in range(n_cells)])
        expr.to_csv(os.path.join(d, "ExpressionData.csv"))
        # p-values: TF1-4 and G1-G20 significant after Bonferroni (0.01/31), TF5-6, G21-24 not
        p = [1e-6] * 4 + [0.5] * 2 + [1e-7] * 20 + [0.2] * 4 + [1e-9]
        var = list(np.linspace(1, 2, 6)) + list(np.arange(20, 0, -1.0)) + [30.0] * 4 + [0.0]
        pd.DataFrame({"VGAMpValue": p, "Variance": var}, index=names).to_csv(os.path.join(d, "GeneOrdering.csv"))
        pd.DataFrame({"PseudoTime": rng.random(n_cells)}, index=expr.columns).to_csv(os.path.join(d, "PseudoTime.csv"))
    nd = os.path.join(root, "Networks")
    os.makedirs(os.path.join(nd, sp), exist_ok=True)
    cap = (lambda g: g.capitalize()) if mouse else (lambda g: g)
    tf_dir = nd if tfs_in_networks else root
    pd.DataFrame({"TF": [cap(t) for t in TFS]}).to_csv(os.path.join(tf_dir, f"{sp}-tfs.csv"), index=False)
    open(os.path.join(root, "README.txt"), "w").write("BEELINE networks\n")
    edges = [("TF1", "G1"), ("TF1", "G2"), ("TF2", "G3"), ("TF5", "G1"), ("TF1", "G20"), ("G1", "G2"), ("TF2", "TF2"),
             ("TF1", "G1")]
    net = pd.DataFrame([(cap(a), cap(b)) for a, b in edges], columns=["Gene1", "Gene2"])
    if mouse:
        net.to_csv(os.path.join(nd, sp, "mHSC-ChIP-seq-network.csv"), index=False)
        net.to_csv(os.path.join(nd, sp, "Non-Specific-ChIP-seq-network.csv"), index=False)
    else:
        net.to_csv(os.path.join(nd, sp, "HepG2-ChIP-seq-network.csv"), index=False)
        net.to_csv(os.path.join(nd, sp, "hESC-ChIP-seq-network.csv"), index=False)
        net.to_csv(os.path.join(nd, sp, "Non-specific-ChIP-seq-network.csv"), index=False)
    net.to_csv(os.path.join(nd, sp, "STRING-network.csv"), index=False)
    return root


def test_gene_selection_follows_beeline_generateExpInputs(tmp_path):
    root = make_mock_beeline(str(tmp_path))
    ds = D.load_beeline_real(root, "hHep", "ChIP-seq", n_top_genes=10, verbose=False)
    # significant TFs only (TF5/TF6 fail the Bonferroni cutoff) + the 10 highest-variance significant non-TF genes
    # (G21-24 have the largest variance but are not significant); alphabetical order as in BEELINE
    assert ds.genes == sorted(["TF1", "TF2", "TF3", "TF4"] + [f"G{i}" for i in range(1, 11)])
    assert ds.kind == "real" and ds.norm == "none" and ds.meta["input_scale"] == "log2"
    assert np.allclose(ds.logX, ds.X)                                # already log-scaled: no second normalisation
    # reference: both ends selected, no self loop, no duplicates (TF5->G1, TF1->G20, TF2->TF2 and the duplicate go)
    assert set(zip(ds.truth.Gene1, ds.truth.Gene2)) == {("TF1", "G1"), ("TF1", "G2"), ("TF2", "G3"), ("G1", "G2")}
    assert ds.X_context.shape == (ds.n_cells, 31) and ds.context_genes[-1] == "ZERO1"
    assert ds.pseudotime.shape == (ds.n_cells,)


def test_beeline_edge_universe(tmp_path):
    root = make_mock_beeline(str(tmp_path))
    ds = D.load_beeline_real(root, "hHep", "STRING", n_top_genes=10, verbose=False)
    # G1 regulates G2 in the reference -> it becomes a candidate regulator although it is not on the TF list
    assert "G1" in ds.tfs and set(ds.meta["eval_regulators"]) == {"TF1", "TF2", "G1"}
    M = ds.candidate_mask()
    rows = {ds.tfs[i] for i in np.flatnonzero(M.any(1))}
    cols = {ds.genes[j] for j in np.flatnonzero(M.any(0))}
    assert rows == {"TF1", "TF2", "G1"} and cols == {"TF1", "TF2", "G1", "G2", "G3"}
    assert int(ds.truth_matrix()[M].sum()) == 4 and M.sum() == 3 * 5 - 3     # TF->gene universe without self loops
    assert list(ds.eval_tf_rows()) == [ds.tfs.index(t) for t in ds.tfs if t in rows]
    alt = D.load_beeline_real(root, "hHep", "STRING", n_top_genes=10, eval_universe="all", verbose=False)
    assert "G1" not in alt.tfs and alt.candidate_mask().sum() == 4 * (alt.n_genes - 1)
    assert set(zip(alt.truth.Gene1, alt.truth.Gene2)) == {("TF1", "G1"), ("TF1", "G2"), ("TF2", "G3")}


def test_network_file_names_of_the_zenodo_archive(tmp_path):
    root = make_mock_beeline(str(tmp_path))
    for s, n in [("hESC", "ChIP-seq"), ("hHep", "Non-specific-ChIP-seq"), ("hESC", "STRING")]:
        assert D.load_beeline_real(root, s, n, n_top_genes=10, verbose=False).truth.shape[0] > 0
    mroot = make_mock_beeline(str(tmp_path / "m"), mouse=True)
    for n in ("ChIP-seq", "Non-specific-ChIP-seq", "STRING"):     # mHSC-ChIP-seq, Non-*S*pecific, STRING-network.csv
        ds = D.load_beeline_real(mroot, "mHSC-E", n, n_top_genes=10, verbose=False)
        assert ds.meta["species"] == "mouse" and ds.truth.shape[0] > 0
    with pytest.raises(ValueError):
        D.load_beeline_real(mroot, "mHSC-E", "lofgof", verbose=False)
    assert os.path.exists(os.path.join(root, "human-tfs.csv"))           # top level, as in BEELINE-Networks.zip
    alt = make_mock_beeline(str(tmp_path / "alt"), tfs_in_networks=True)  # also accepted inside Networks/
    assert D.load_beeline_real(alt, "hHep", "ChIP-seq", n_top_genes=10, verbose=False).n_genes == 14


def test_gene_names_spelt_in_another_case(tmp_path):
    """A data set whose expression data write gene names in another case than the TF list / networks (exact matching
    finds no TF and no edge) is matched ignoring case; data sets whose names match are read exactly as before."""
    same = make_mock_beeline(str(tmp_path / "same"), mouse=True)
    upper = make_mock_beeline(str(tmp_path / "upper"), mouse=True, expr_upper=True)
    for n in ("ChIP-seq", "STRING"):
        a = D.load_beeline_real(same, "mHSC-E", n, n_top_genes=10, verbose=False)
        b = D.load_beeline_real(upper, "mHSC-E", n, n_top_genes=10, verbose=False)
        assert "Tf1" in a.tfs and "TF1" in b.tfs                     # the expression data's spelling is kept
        assert sorted(g.upper() for g in a.genes) == sorted(b.genes)
        assert sorted(t.upper() for t in a.tfs) == sorted(b.tfs)
        assert {(x.upper(), y.upper()) for x, y in zip(a.truth.Gene1, a.truth.Gene2)} == set(zip(b.truth.Gene1, b.truth.Gene2))
        assert a.candidate_mask().sum() == b.candidate_mask().sum() > 0
    # names that do not match at all: a clear error instead of an empty benchmark
    pd.DataFrame({"TF": ["Xyz1", "Xyz2"]}).to_csv(os.path.join(same, "mouse-tfs.csv"), index=False)
    pd.DataFrame({"Gene1": ["Xyz1"], "Gene2": ["Xyz3"]}).to_csv(
        os.path.join(same, "Networks", "mouse", "STRING-network.csv"), index=False)
    with pytest.raises(ValueError, match="gene names"):
        D.load_beeline_real(same, "mHSC-E", "STRING", n_top_genes=10, verbose=False)


def test_ortholog_map_matches_symbols_in_another_case(tmp_path):
    from grnfm.data.orthologs import OrthologMap, load_ortholog_map
    from grnfm.models.official import _lookup
    f = tmp_path / "orth.csv"
    f.write_text("mouse,human\nTrp53,TP53\nAbc,A1\nABC,A2\n")
    om = load_ortholog_map(str(f))
    assert isinstance(om, OrthologMap) and len(om) == 3
    assert om.get("Trp53") == om.get("TRP53") == om.get("trp53") == "TP53"
    assert om.get("ABC") == "A2" and om.get("Abc") == "A1"          # the exact spelling wins
    assert om.get("Unknown", "x") == "x"
    vocab = {"TP53": 7}
    assert _lookup(vocab, "TRP53", om) == 7 and _lookup(vocab, "TRP53", {"Trp53": "TP53"}) is None


def test_saved_real_dataset_keeps_the_universe(tmp_path):
    root = make_mock_beeline(str(tmp_path))
    ds = D.load_beeline_real(root, "hHep", "STRING", n_top_genes=10, verbose=False)
    d = D.save_dataset(ds, str(tmp_path / "out"))
    back = D.load_dataset(d)
    assert back.norm == "none" and np.array_equal(back.candidate_mask(), ds.candidate_mask())
    assert np.array_equal(back.truth_matrix(), ds.truth_matrix())


def test_scale_detection_and_inverse():
    counts = np.array([[0, 3, 100], [5, 0, 41]], float)
    assert D.detect_expression_scale(counts) == "counts"
    assert D.detect_expression_scale(np.log2(counts + 1)) == "log2"
    assert D.detect_expression_scale(np.log2(counts + 1), "ln") == "ln"
    assert np.allclose(to_linear(np.log2(counts + 1), "log2"), counts)
    assert np.allclose(to_linear(np.log1p(counts), "ln"), counts)
    assert (to_linear(np.array([[-1.0, 2.0]]), "log2") >= 0).all()
