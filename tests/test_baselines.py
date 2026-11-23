import numpy as np

from grnfm.baselines import classical as C
from grnfm.evaluation.metrics import evaluate_scores


def test_all_baselines_run_and_beat_chance_on_linear(li):
    sc = C.run_baselines(li.logX, li.tf_idx, genie3_trees=60, grnboost_estimators=100, n_jobs=1)
    for name, S in sc.items():
        assert S.shape == (len(li.tfs), li.n_genes) and np.isfinite(S).all()
    df = evaluate_scores(li, sc).set_index("method")
    assert df.loc["genie3", "auroc"] > 0.65 and df.loc["pearson", "auroc"] > 0.6


def test_genie3_importance_ignores_self(li):
    S = C.genie3(li.logX, li.tf_idx, n_estimators=20, n_jobs=1)
    assert all(S[i, t] == 0 for i, t in enumerate(li.tf_idx))
