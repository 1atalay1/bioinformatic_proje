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
