"""Geneformer-style model (Theodoris et al., Nature 2023) built on HuggingFace ``BertForMaskedLM``.

Geneformer is a BERT encoder that reads a cell as the *rank-ordered list of expressed genes* (rank value encoding)
and is pre-trained by masked-token prediction.  Real checkpoints (``Geneformer-V1-10M`` 6L/256d, ``V2-104M`` 12L/
768d, ...) are plain ``BertForMaskedLM`` directories, so :func:`load_official_geneformer` simply calls
``from_pretrained``.  Small randomly initialised instances (``make_mini_geneformer``) are used when no checkpoint
is available.  Attention is requested with the *eager* attention implementation so that the weights can be read out.
"""
from __future__ import annotations

import pickle

import numpy as np
import torch
from transformers import BertConfig, BertForMaskedLM

PAD_ID, MASK_ID = 0, 1


def make_mini_geneformer(vocab_size: int, hidden: int = 64, layers: int = 2, heads: int = 4, inter: int = 128,
                         max_len: int = 512, dropout: float = 0.1) -> BertForMaskedLM:
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                     intermediate_size=inter, max_position_embeddings=max_len, hidden_act="relu",
                     hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout, type_vocab_size=2,
                     layer_norm_eps=1e-12, initializer_range=0.02, pad_token_id=PAD_ID, model_type="bert")
    cfg._attn_implementation = "eager"
    return BertForMaskedLM(cfg)


def load_official_geneformer(path: str, device: str = "cpu") -> BertForMaskedLM:
    """Load a released Geneformer checkpoint directory (HuggingFace: ctheodoris/Geneformer)."""
    m = BertForMaskedLM.from_pretrained(path, attn_implementation="eager", output_attentions=True)
    return m.to(device).eval()


class GeneformerTokenizer:
    """Rank-value encoding with Geneformer's dictionaries.

    ``token_dict``  : {Ensembl id -> token id}                 (``token_dictionary_gc*.pkl``)
    ``median_dict`` : {Ensembl id -> median non-zero expr.}    (``gene_median_dictionary_gc*.pkl``)
    ``symbol2ens``  : {gene symbol -> Ensembl id}              (``gene_name_id_dict_gc*.pkl``)
    """

    def __init__(self, token_dict_pkl: str, median_dict_pkl: str, name_id_pkl: str, max_len: int = 2048):
        self.tok = pickle.load(open(token_dict_pkl, "rb"))
        self.med = pickle.load(open(median_dict_pkl, "rb"))
        self.sym = pickle.load(open(name_id_pkl, "rb"))
        self.max_len = max_len

    def encode(self, X: np.ndarray, genes: list[str]):
        """X: raw counts (cells x genes).  Returns (token-id arrays in rank order, kept gene indices)."""
        seqs, _, keep = self.encode_with_positions(X, genes)
        return seqs, keep

    def encode_with_positions(self, X: np.ndarray, genes: list[str]):
        """Like :meth:`encode` but also returns, per cell, the indices (into the kept-gene list) in rank order."""
        ens = [self.sym.get(g, g) for g in genes]
        keep = [i for i, e in enumerate(ens) if e in self.tok and e in self.med]
        ids = np.array([self.tok[ens[i]] for i in keep])
        med = np.array([self.med[ens[i]] for i in keep])
        Xk = X[:, keep]
        tot = X.sum(1, keepdims=True)
        tot[tot == 0] = 1.0
        norm = Xk / tot * 1e4 / med[None, :]
        seqs, poss = [], []
        for r in range(X.shape[0]):
            nz = np.flatnonzero(Xk[r] > 0)
            o = nz[np.argsort(-norm[r, nz], kind="stable")][: self.max_len]
            seqs.append(ids[o])
            poss.append(o)
        return seqs, poss, keep


def pad_sequences(seqs: list[np.ndarray], pad_id: int = PAD_ID):
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
    ids_t = torch.from_numpy(ids)
    return ids_t, (ids_t != pad_id).long()
