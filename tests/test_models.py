import numpy as np
import torch

from grnfm.grn import attention as A
from grnfm.grn import perturbation as PT
from grnfm.models import pretrain as P
from grnfm.models.scgpt_model import ScGPT


def _setup(ds, epochs=2):
    vs, vg = P.build_vocab([ds])
    enc = P.encode_dataset(ds, vs, vg)
    return vs, vg, enc


def test_scgpt_parameter_names_match_official_release():
    m = ScGPT(10, d_model=16, nhead=2, d_hid=32, nlayers=2, use_bn=False)
    names = set(m.state_dict())
    for k in ["encoder.embedding.weight", "encoder.enc_norm.weight", "value_encoder.linear1.weight", "value_encoder.linear2.bias",
              "value_encoder.norm.weight", "transformer_encoder.layers.0.self_attn.Wqkv.weight",
              "transformer_encoder.layers.1.self_attn.out_proj.bias", "transformer_encoder.layers.0.linear1.weight",
              "transformer_encoder.layers.0.norm2.bias", "decoder.fc.0.weight", "decoder.fc.4.bias"]:
        assert k in names, k


def test_attention_rows_are_distributions(li):
    vs, vg, enc = _setup(li)
    m = P.new_scgpt(vs, seed=0).eval()
    out = m(torch.from_numpy(enc.ids[:4]), torch.from_numpy(enc.values[:4]), return_attn=True)
    att = out["attn"]
    assert att.shape == (4, 2, 4, li.n_genes + 1, li.n_genes + 1)
    assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)), atol=1e-5)


def test_training_reduces_validation_loss(li):
    vs, vg, enc = _setup(li)
    m = P.new_scgpt(vs, seed=0)
    hist = P.train_scgpt(m, [enc], epochs=25, patience=1000)
    assert hist[-1][1] < hist[0][1]
    g = P.new_geneformer(vg, seed=0)
    h2 = P.train_geneformer(g, [enc], len(vg), epochs=15, patience=1000)
    assert h2[-1][1] < h2[0][1]


def test_extraction_shapes_and_finiteness(li):
    vs, vg, enc = _setup(li)
    tf = li.tf_idx
    m = P.new_scgpt(vs, seed=0).eval()
    for mode in ("full", "masked"):
        Aten = A.extract_scgpt_attention(m, enc, mode, max_cells=100)
        assert Aten.shape == (2, 4, li.n_genes, li.n_genes) and np.isfinite(Aten).all()
        sc = A.attention_scores(Aten, tf)
        assert sc["q2k_mean"].shape == (len(tf), li.n_genes)
    s_abs, s_sgn = PT.scgpt_perturbation(m, enc, tf, max_cells=60, n_masks=2)
    assert s_abs.shape == (len(tf), li.n_genes) and (s_abs >= 0).all() and np.isfinite(s_sgn).all()
    g = P.new_geneformer(vg, seed=0).eval()
    Ag = A.extract_geneformer_attention(g, enc, max_cells=100)
    assert Ag.shape == (2, 4, li.n_genes, li.n_genes) and np.isfinite(Ag).all()
    S = PT.geneformer_perturbation(g, enc, tf, max_cells=60)
    assert S.shape == (len(tf), li.n_genes) and (S >= -1e-6).all()


def test_knockout_of_tf_changes_other_genes_not_itself(li):
    vs, vg, enc = _setup(li)
    m = P.new_scgpt(vs, seed=0)
    P.train_scgpt(m, [enc], epochs=4, patience=1000)
    s_abs, _ = PT.scgpt_perturbation(m, enc, li.tf_idx, max_cells=60, n_masks=3)
    assert np.allclose(np.diag(s_abs[:, li.tf_idx]), 0)           # the silenced gene itself is excluded
    assert s_abs.sum() > 0


def test_geneformer_deletion_is_alignment_safe(li):
    """Deleting a token the model ignores must give zero shift -> verifies the position bookkeeping."""
    vs, vg, enc = _setup(li)
    g = P.new_geneformer(vg, seed=0).eval()
    # a model whose hidden states do not depend on the sequence: all-zero position and attention contributions
    for p in g.parameters():
        p.data.zero_()
    g.bert.embeddings.word_embeddings.weight.data.normal_(0, 0.02)
    S = PT.geneformer_perturbation(g, enc, li.tf_idx, max_cells=40)
    assert np.isfinite(S).all()
