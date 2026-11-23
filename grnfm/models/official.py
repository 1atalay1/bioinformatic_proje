"""Run the *real* pre-trained foundation models (scGPT / Geneformer checkpoints) through the same GRN read-outs.

None of this can be exercised inside an offline sandbox, because the weights live on Google Drive (scGPT) and
HuggingFace (Geneformer).  The code paths are covered by tests that use architecture-compatible *mock* checkpoints
(``tests/test_official_adapters.py``); the scientific claim "real scGPT/Geneformer learn / do not learn regulation"
therefore needs a run on a machine with network access (see README.txt, section 6).
"""
from __future__ import annotations

import numpy as np

from ..data.datasets import GRNDataset
from ..data.preprocess import bin_values
from ..grn import attention as A
from ..grn import perturbation as PT
from .geneformer_model import GeneformerTokenizer, load_official_geneformer
from .pretrain import EncodedDataset
from .scgpt_model import load_official_scgpt


def _sub_dataset(ds: GRNDataset, keep: list[int]) -> GRNDataset:
    genes = [ds.genes[i] for i in keep]
    tfs = [t for t in ds.tfs if t in set(genes)]
    truth = ds.truth[ds.truth.Gene1.isin(tfs) & ds.truth.Gene2.isin(genes)]
    return GRNDataset(ds.name, ds.family, ds.kind, genes, ds.X[:, keep], tfs, truth, ds.pseudotime, ds.norm, dict(ds.meta))


def _lookup(vocab: dict, g: str):
    for cand in (g, g.upper(), g.capitalize(), g.lower()):
        if cand in vocab:
            return vocab[cand]
    return None


def run_official_scgpt(ds: GRNDataset, model_dir: str, ex: dict, bin_mode: str = "cell", device: str = "cpu"):
    """Attention- and perturbation-based GRN scores of a released scGPT checkpoint on ``ds``.

    Genes missing from the checkpoint's vocabulary are dropped (as in the official tutorials).
    Returns (sub-dataset, {method name: TF x gene score matrix})."""
    model, vocab, n_bins, missing = load_official_scgpt(model_dir, device)
    keep = [i for i, g in enumerate(ds.genes) if _lookup(vocab, g) is not None]
    sub = _sub_dataset(ds, keep)
    tok = np.array([_lookup(vocab, g) for g in sub.genes])
    vals, _ = bin_values(sub.logX, n_bins=n_bins, mode=bin_mode)
    cls = vocab.get("<cls>", 1)
    ids = np.concatenate([np.full((sub.n_cells, 1), cls), np.tile(tok, (sub.n_cells, 1))], 1).astype(np.int64)
    values = np.concatenate([np.zeros((sub.n_cells, 1), np.float32), vals], 1)
    enc = EncodedDataset(sub.name, sub.family, sub.genes, tok, ids, values)
    tf_idx = sub.tf_idx
    out = {}
    Af = A.extract_scgpt_attention(model, enc, "full", max_cells=ex["attn_max_cells"])
    out["scGPT_official_attn"] = A.attention_scores(Af, tf_idx)[A.PRIMARY_ATTENTION]
    pa, _ = PT.scgpt_perturbation(model, enc, tf_idx, ex["pert_max_cells"], ex["pert_masks"], ex["pert_mask_ratio"])
    out["scGPT_official_pert"] = pa
    return sub, out, dict(missing_keys=missing, genes_kept=len(keep), genes_total=ds.n_genes)


def run_official_geneformer(ds: GRNDataset, model_dir: str, token_dict: str, median_dict: str, name_id_dict: str, ex: dict,
                            max_len: int = 2048):
    """Attention and in-silico-deletion scores of a released Geneformer checkpoint (raw counts required)."""
    tk = GeneformerTokenizer(token_dict, median_dict, name_id_dict, max_len)
    seqs, poss, keep = tk.encode_with_positions(ds.X, ds.genes)
    sub = _sub_dataset(ds, keep)
    enc = EncodedDataset(sub.name, sub.family, sub.genes, np.zeros(len(keep), int), seqs=seqs, gf_pos=poss)
    model = load_official_geneformer(model_dir)
    tf_idx = sub.tf_idx
    out = {}
    Ag = A.extract_geneformer_attention(model, enc, max_cells=ex["attn_max_cells"])
    out["Geneformer_official_attn"] = A.attention_scores(Ag, tf_idx)[A.PRIMARY_ATTENTION]
    out["Geneformer_official_pert"] = PT.geneformer_perturbation(model, enc, tf_idx, ex["pert_max_cells"], layer=-2)
    return sub, out, dict(genes_kept=len(keep), genes_total=ds.n_genes)
