import numpy as np
import pandas as pd

from grnfm.data import boolode_sim as bs
from grnfm.data import datasets as D
from grnfm.data.preprocess import bin_values, gene_medians, rank_value_encode
from grnfm.evaluation.metrics import edge_metrics, evaluate_scores


def test_reference_network_signs_linear():
    ref = bs.load_model("dyn-linear").reference_network()
    got = {(a, b): t for a, b, t in ref.values}
    assert got[("g7", "g1")] == "-" and got[("g1", "g2")] == "+" and len(got) == 8


def test_curated_gsd_has_79_edges_like_beeline():
    # BEELINE's published GSD ground truth lists 79 edges (incl. 3 self loops)
    assert len(bs.load_model("GSD").reference_network()) == 79


def test_rule_evaluation_is_safe():
    import pytest
    with pytest.raises(ValueError):
        bs.eval_rule("__import__('os')", {})


def test_simulation_shapes_and_positivity():
    genes, times, traj = bs.simulate_trajectories("dyn-bifurcating", n_cells=50, tmax=4.0, seed=0)
    assert traj.shape[0] == 50 and traj.shape[2] == len(genes) and (traj >= 0).all()
    X, pt = bs.sample_cells(genes, times, traj, 40, seed=0)
    assert X.shape == (40, len(genes)) and pt.between(0, 1).all()


def test_dataset_roundtrip(tmp_path, li):
    D.save_dataset(li, str(tmp_path))
    back = D.load_dataset(str(tmp_path / li.name))
    assert back.genes == li.genes and np.allclose(back.X, li.X, rtol=1e-3) and back.truth_matrix().sum() == li.truth_matrix().sum()


def test_sergio_noise_produces_counts():
    clean = np.abs(np.random.default_rng(0).normal(5, 2, size=(200, 30)))
    noisy = D.add_technical_noise(clean, seed=0)
    assert (noisy >= 0).all() and np.allclose(noisy, np.round(noisy)) and (noisy == 0).mean() > (clean == 0).mean()


def test_binning_and_rank_encoding(li):
    b, edges = bin_values(li.logX, 51, "global")
    assert b.min() >= 0 and b.max() <= 51
    b2, _ = bin_values(li.logX, 51, "cell")
    assert b2.shape == b.shape
    seqs = rank_value_encode(li.X, gene_medians(li.X))
    assert len(seqs[0]) == li.n_genes and sorted(seqs[0].tolist()) == list(range(li.n_genes))


def test_metrics_perfect_inverse_and_ties():
    truth = np.zeros((4, 5), dtype=int)
    truth[0, 1] = truth[1, 2] = truth[2, 3] = 1
    mask = np.ones_like(truth, dtype=bool)
    assert edge_metrics(truth.astype(float), truth, mask)["auroc"] == 1.0
    assert edge_metrics(-truth.astype(float), truth, mask)["auroc"] == 0.0
    m = edge_metrics(np.zeros_like(truth, dtype=float), truth, mask)       # all tied: expected value of a random draw
    assert abs(m["auroc"] - 0.5) < 1e-9 and abs(m["epr"] - 1.0) < 1e-9
    assert abs(edge_metrics(truth.astype(float), truth, mask)["aupr_ratio"] - 1 / truth.mean()) < 1e-9


def test_evaluate_scores_table(li):
    rng = np.random.default_rng(0)
    df = evaluate_scores(li, {"rand": rng.random((li.n_genes, li.n_genes))})
    assert set(["auroc", "aupr", "aupr_ratio", "epr"]).issubset(df.columns)
