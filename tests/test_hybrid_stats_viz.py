import numpy as np
import pandas as pd

from grnfm.analysis import stats as S
from grnfm.analysis.interactive import build_explorer
from grnfm.analysis.interpret import error_taxonomy, motif_recall
from grnfm.baselines import classical as C
from grnfm.evaluation.metrics import edge_metrics, rank_normalise
from grnfm.hybrid import gnn


def test_hybrid_leave_family_out(li, hsc):
    graphs = []
    for ds in (li, hsc, li, hsc):
        sc = C.run_baselines(ds.logX, ds.tf_idx, genie3_trees=30, grnboost_estimators=40, n_jobs=1)
        prior = [sc[m] for m in ("pearson", "mutual_info", "genie3", "grnboost2")]
        mask, truth = ds.candidate_mask(), ds.truth_matrix()
        edge = np.stack([rank_normalise(s, mask) for s in prior], -1)
        A = gnn.build_prior_graph(prior, ds.tf_idx, ds.n_genes, k=3)
        assert np.allclose(A, A.T)
        nodes = np.random.default_rng(0).normal(size=(ds.n_genes, 6))
        graphs.append(gnn.make_graph(nodes, A, edge, truth, mask, ds.tf_idx))
    res = gnn.leave_family_out(graphs, held_out=0, val=1, epochs=40, seeds=(0,))
    assert set(res) == set(gnn.VARIANTS)
    g = graphs[0]
    truth, mask = li.truth_matrix(), li.candidate_mask()
    for v, M in res.items():
        assert M.shape == truth.shape and (M[mask] > 0).all() and (M[~mask] == 0).all()
    assert edge_metrics(res["prior_only"], truth, mask)["auroc"] > 0.55


def test_statistics():
    rng = np.random.default_rng(0)
    M = pd.DataFrame({"a": rng.normal(0.8, 0.02, 20), "b": rng.normal(0.6, 0.02, 20), "c": rng.normal(0.55, 0.02, 20), "random": rng.normal(0.5, 0.02, 20)})
    M.index = [f"d{i}" for i in range(20)]
    assert S.friedman(M)["p"] < 1e-6
    assert list(S.average_ranks(M).index)[0] == "a"
    W = S.pairwise_wilcoxon(M, reference="a")
    assert W.significant.all()
    assert abs(S.nemenyi_cd(30, 10) - 3.164 * np.sqrt(10 * 11 / (6 * 30))) < 0.02       # Demsar (2006) q_0.05(k=10)
    m, lo, hi = S.bootstrap_ci(M["a"])
    assert lo < m < hi


def test_interpretation_and_explorer(tmp_path, hsc):
    rng = np.random.default_rng(0)
    perfect = hsc.truth_matrix().astype(float) + 1e-3 * rng.random((len(hsc.tfs), hsc.n_genes))
    tax = error_taxonomy(hsc, perfect)
    assert tax["true edge"] > 0.99 and abs(sum(tax.values()) - 1) < 1e-9
    mt = motif_recall(hsc, perfect)
    assert mt.recovered.mean() > 0.99
    mask = hsc.candidate_mask()
    path = build_explorer([dict(name=hsc.name, genes=hsc.genes, tfs=hsc.tfs, mask=mask,
                                truth=[[a, b, t] for a, b, t in hsc.truth.itertuples(index=False) if a != b],
                                scores={"genie3": perfect}, auroc={"genie3": 1.0}, aupr_ratio={"genie3": 4.0})], str(tmp_path / "x.html"))
    html = open(path, encoding="utf-8").read()
    assert "Gata1" in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html
