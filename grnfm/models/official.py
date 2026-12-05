"""Run the *real* pre-trained foundation models (scGPT / Geneformer checkpoints) through the same GRN read-outs.

The weights live on Google Drive (scGPT) and HuggingFace (Geneformer); ``scripts/download_real_data.py`` fetches
them and ``notebooks/colab_real_models.ipynb`` runs everything on a Colab GPU.  The code paths are covered by tests
with architecture-compatible *mock* checkpoints (``tests/test_official_adapters.py``).

Every ``run_official_*`` returns ``(sub, scores, info)``:
    sub     the data set restricted to the genes the model knows (use :func:`common_panel` first to give both models
            and the classical baselines the same genes)
    scores  {method name: (n_tf x n_gene) score matrix}
    info    bookkeeping, incl. ``info["gene_embeddings"]`` (n_gene x d) for the hybrid GNN

``ex`` (extraction settings): attn_max_cells, pert_max_cells, pert_masks, pert_mask_ratio and optionally
batch_size (attention / embeddings, default 8), pert_batch_size (default 64), emb_max_cells (default 500),
gf_null ("position_matched" | "none", default position_matched), gf_layer (default -2, Geneformer's convention).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from ..data.datasets import GRNDataset
from ..data.preprocess import bin_values, to_linear
from ..grn import attention as A
from ..grn import embeddings as E
from ..grn import perturbation as PT
from .geneformer_model import GeneformerTokenizer, load_official_geneformer, random_init_like
from .pretrain import EncodedDataset
from .scgpt_model import ScGPT, load_official_scgpt


def _sub_dataset(ds: GRNDataset, keep: list[int]) -> GRNDataset:
    return ds.subset_genes(keep)


def _lookup(vocab: dict, g: str, ortholog_map: dict | None = None):
    h = (ortholog_map or {}).get(g, g)
    for cand in (h, h.upper(), g, g.upper(), g.capitalize(), g.lower()):
        if cand in vocab:
            return vocab[cand]
    return None


def _linear_expression(ds: GRNDataset, context: bool):
    """(cells x genes linear-scale matrix, gene names) for Geneformer: the full transcriptome when available."""
    scale = ds.meta.get("input_scale", "counts")       # simulated data sets hold raw (linear) expression in X
    if context and ds.X_context is not None:
        return to_linear(ds.X_context, scale), list(ds.context_genes)
    return to_linear(ds.X, scale), list(ds.genes)


def scgpt_known(model_dir: str, genes: list[str], ortholog_map: dict | None = None) -> list[int]:
    vocab = json.load(open(os.path.join(model_dir, "vocab.json")))
    return [i for i, g in enumerate(genes) if _lookup(vocab, g, ortholog_map) is not None]


def geneformer_known(token_dict: str, median_dict: str, name_id_dict: str, genes: list[str],
                     ortholog_map: dict | None = None) -> list[int]:
    """Indices of the genes Geneformer can read out: known to the model and, when several genes map to one Ensembl
    id (mouse genes sharing a human ortholog), only the first - as :meth:`GeneformerTokenizer.encode_with_positions`
    keeps them."""
    tk = GeneformerTokenizer(token_dict, median_dict, name_id_dict, ortholog_map=ortholog_map)
    out, seen = [], set()
    for i, g in enumerate(genes):
        e = tk.ensembl(g)
        if e is not None and e not in seen:
            seen.add(e)
            out.append(i)
    return out


def common_panel(ds: GRNDataset, scgpt_dir: str | None = None, gf_dicts: tuple | None = None,
                 ortholog_map: dict | None = None) -> tuple[GRNDataset, dict]:
    """Restrict ``ds`` to the genes known to every given model, so that all methods are compared on one panel."""
    keep = set(range(ds.n_genes))
    info = dict(genes_total=ds.n_genes)
    if scgpt_dir:
        k = scgpt_known(scgpt_dir, ds.genes, ortholog_map)
        info["genes_known_scgpt"] = len(k)
        keep &= set(k)
    if gf_dicts:
        k = geneformer_known(*gf_dicts, ds.genes, ortholog_map)
        info["genes_known_geneformer"] = len(k)
        keep &= set(k)
    keep = sorted(keep)
    info["genes_common"] = len(keep)
    return (ds if len(keep) == ds.n_genes else ds.subset_genes(keep)), info


def _tf_rows(sub: GRNDataset):
    rows = sub.eval_tf_rows()
    return None if len(rows) == len(sub.tfs) else rows


def random_init_scgpt(model: ScGPT, seed: int = 0) -> ScGPT:
    """Same architecture as ``model``, freshly initialised (untrained control)."""
    torch.manual_seed(seed)
    return ScGPT(**model.cfg).to(next(model.parameters()).device).eval()


def run_official_scgpt(ds: GRNDataset, model_dir: str, ex: dict, bin_mode: str = "cell", device: str = "cpu",
                       ortholog_map: dict | None = None, random_init: bool = False, seed: int = 0,
                       tag: str = "scGPT_official"):
    """Attention- and perturbation-based GRN scores of a released scGPT checkpoint on ``ds``.

    Genes missing from the checkpoint's vocabulary are dropped (as in the official tutorials).  ``random_init``
    replaces the weights by a fresh initialisation of the same architecture (the untrained control)."""
    model, vocab, n_bins, missing = load_official_scgpt(model_dir, device)
    if random_init:
        model = random_init_scgpt(model, seed)
    keep = [i for i, g in enumerate(ds.genes) if _lookup(vocab, g, ortholog_map) is not None]
    sub = ds if len(keep) == ds.n_genes else ds.subset_genes(keep)
    tok = np.array([_lookup(vocab, g, ortholog_map) for g in sub.genes])
    vals, _ = bin_values(sub.logX, n_bins=n_bins, mode=bin_mode)
    cls = vocab.get("<cls>", 1)
    ids = np.concatenate([np.full((sub.n_cells, 1), cls), np.tile(tok, (sub.n_cells, 1))], 1).astype(np.int64)
    values = np.concatenate([np.zeros((sub.n_cells, 1), np.float32), vals], 1)
    enc = EncodedDataset(sub.name, sub.family, sub.genes, tok, ids, values)
    tf_idx = sub.tf_idx
    bs = ex.get("batch_size", 8)
    out = {}
    Af = A.extract_scgpt_attention(model, enc, "full", batch_size=bs, max_cells=ex["attn_max_cells"])
    out[f"{tag}_attn"] = A.attention_scores(Af, tf_idx)[A.PRIMARY_ATTENTION]
    pa, _ = PT.scgpt_perturbation(model, enc, tf_idx, ex["pert_max_cells"], ex["pert_masks"], ex["pert_mask_ratio"],
                                  batch_size=ex.get("pert_batch_size", 64), tf_rows=_tf_rows(sub))
    out[f"{tag}_pert"] = pa
    emb = E.scgpt_gene_embeddings(model, enc, max_cells=ex.get("emb_max_cells", 500), batch_size=bs)
    info = dict(missing_keys=missing, unused_checkpoint_keys=getattr(model, "unused_checkpoint_keys", []),
                genes_kept=len(keep), genes_total=ds.n_genes, n_layers=len(model.transformer_encoder.layers),
                d_model=model.d_model, random_init=random_init, gene_embeddings=emb)
    return sub, out, info


def run_official_geneformer(ds: GRNDataset, model_dir: str, token_dict: str, median_dict: str, name_id_dict: str,
                            ex: dict, max_len: int = 2048, device: str = "cpu", ortholog_map: dict | None = None,
                            random_init: bool = False, seed: int = 0, special_tokens="auto", use_context: bool = True,
                            tag: str = "Geneformer_official"):
    """Attention and in-silico-deletion scores of a released Geneformer checkpoint.

    Each cell is rank-value encoded over its whole transcriptome (``ds.X_context``, converted back to a linear scale
    from BEELINE's log values) and read out on the panel genes only; ``use_context=False`` encodes the panel alone.
    The deletion read-out is null-corrected (``ex["gf_null"]``, default position_matched)."""
    model = load_official_geneformer(model_dir, device)
    if random_init:
        model = random_init_like(model, seed)
    max_len = min(max_len, model.config.max_position_embeddings)
    tk = GeneformerTokenizer(token_dict, median_dict, name_id_dict, max_len, special_tokens, ortholog_map)
    X, genes = _linear_expression(ds, use_context)
    seqs, poss, keep = tk.encode_with_positions(X, genes, panel=ds.genes)
    sub = ds if len(keep) == ds.n_genes else ds.subset_genes(keep)
    cells = [i for i, p in enumerate(poss) if (np.asarray(p) >= 0).any()]     # cells expressing >= 1 panel gene
    enc = EncodedDataset(sub.name, sub.family, sub.genes, np.zeros(len(keep), int),
                         seqs=[seqs[i] for i in cells], gf_pos=[poss[i] for i in cells])
    tf_idx = sub.tf_idx
    bs, layer = ex.get("batch_size", 8), ex.get("gf_layer", -2)
    out = {}
    Ag = A.extract_geneformer_attention(model, enc, batch_size=bs, max_cells=ex["attn_max_cells"])
    out[f"{tag}_attn"] = A.attention_scores(Ag, tf_idx)[A.PRIMARY_ATTENTION]
    out[f"{tag}_pert"] = PT.geneformer_perturbation(model, enc, tf_idx, ex["pert_max_cells"], batch_size=bs, layer=layer,
                                                    null=ex.get("gf_null", "position_matched"), tf_rows=_tf_rows(sub))
    emb = E.geneformer_gene_embeddings(model, enc, max_cells=ex.get("emb_max_cells", 500), batch_size=bs, layer=layer)
    lens = [len(s) for s in enc.seqs]
    info = dict(genes_kept=len(keep), genes_total=ds.n_genes, cells_used=len(cells), context_genes=len(genes),
                mean_tokens_per_cell=float(np.mean(lens)) if lens else 0.0, special_tokens=tk.special,
                max_len=max_len, n_layers=model.config.num_hidden_layers, d_model=model.config.hidden_size,
                random_init=random_init, gene_embeddings=emb)
    return sub, out, info
