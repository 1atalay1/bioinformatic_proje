"""Geneformer-style model (Theodoris et al., Nature 2023) built on HuggingFace ``BertForMaskedLM``.

Geneformer is a BERT encoder that reads a cell as the *rank-ordered list of expressed genes* (rank value encoding)
and is pre-trained by masked-token prediction.  Real checkpoints (``Geneformer-V1-10M`` 6L/256d, ``V2-104M`` 12L/
768d, ...) are plain ``BertForMaskedLM`` directories, so :func:`load_official_geneformer` simply calls
``from_pretrained``.  Small randomly initialised instances (``make_mini_geneformer``) are used when no checkpoint
is available.  Attention is requested with the *eager* attention implementation so that the weights can be read out.
"""
from __future__ import annotations

import copy
import pickle

import numpy as np
import torch
from transformers import BertConfig, BertForMaskedLM

PAD_ID, MASK_ID = 0, 1
CONTEXT_POS = -1      # gf_pos value of a token whose gene is context only (not in the evaluated panel)
SPECIAL_POS = -2      # gf_pos value of <cls> / <eos>


def make_mini_geneformer(vocab_size: int, hidden: int = 64, layers: int = 2, heads: int = 4, inter: int = 128,
                         max_len: int = 512, dropout: float = 0.1) -> BertForMaskedLM:
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                     intermediate_size=inter, max_position_embeddings=max_len, hidden_act="relu",
                     hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout, type_vocab_size=2,
                     layer_norm_eps=1e-12, initializer_range=0.02, pad_token_id=PAD_ID, model_type="bert")
    cfg._attn_implementation = "eager"
    return BertForMaskedLM(cfg)


def load_official_geneformer(path: str, device: str = "cpu") -> BertForMaskedLM:
    """Load a released Geneformer checkpoint directory (HuggingFace: ctheodoris/Geneformer, e.g. Geneformer-V1-10M).

    Eager attention is requested so that attention maps can be returned; they are only computed when a call asks for
    them (``output_attentions=True``) - setting it in the config would keep the maps of every layer in memory on
    every forward pass of the perturbation read-out."""
    try:
        m = BertForMaskedLM.from_pretrained(path, attn_implementation="eager")
    except TypeError:                                   # transformers < 4.36
        m = BertForMaskedLM.from_pretrained(path)
    m.config.output_attentions = False
    return m.to(device).eval()


def random_init_like(model: BertForMaskedLM, seed: int = 0) -> BertForMaskedLM:
    """Same architecture as ``model``, freshly initialised (untrained control)."""
    torch.manual_seed(seed)
    cfg = copy.deepcopy(model.config)
    cfg._attn_implementation = "eager"
    return BertForMaskedLM(cfg).to(next(model.parameters()).device).eval()


class GeneformerTokenizer:
    """Rank-value encoding with Geneformer's dictionaries.

    ``token_dict``  : {Ensembl id -> token id}                 (``token_dictionary_gc*.pkl``)
    ``median_dict`` : {Ensembl id -> median non-zero expr.}    (``gene_median_dictionary_gc*.pkl``)
    ``symbol2ens``  : {gene symbol -> Ensembl id}              (``gene_name_id_dict_gc*.pkl``)

    Gene names are matched as given, then upper-cased (mouse ``Sox2`` -> human ``SOX2``); ``ortholog_map``
    ({mouse symbol: human symbol}, see :mod:`grnfm.data.orthologs`) is applied first.  Ensembl ids are accepted
    directly.  ``special_tokens="auto"`` adds <cls> ... <eos> when the token dictionary has them (Geneformer V2,
    gc104M dictionaries); V1 (gc30M) has none.
    """

    def __init__(self, token_dict_pkl: str, median_dict_pkl: str, name_id_pkl: str, max_len: int = 2048,
                 special_tokens="auto", ortholog_map: dict | None = None):
        self.tok = pickle.load(open(token_dict_pkl, "rb"))
        self.med = pickle.load(open(median_dict_pkl, "rb"))
        self.sym = pickle.load(open(name_id_pkl, "rb"))
        self.sym_upper = {}
        for k, v in self.sym.items():
            self.sym_upper.setdefault(str(k).upper(), v)
        self.ortholog_map = ortholog_map if ortholog_map is not None else {}   # keeps an OrthologMap's case-insensitive get
        self.max_len = max_len
        self.pad_id = self.tok.get("<pad>", PAD_ID)
        self.cls_id, self.eos_id = self.tok.get("<cls>"), self.tok.get("<eos>")
        if special_tokens == "auto":
            special_tokens = self.cls_id is not None and self.eos_id is not None
        if special_tokens and (self.cls_id is None or self.eos_id is None):
            raise ValueError("special tokens requested but the token dictionary has no <cls>/<eos>")
        self.special = bool(special_tokens)

    def ensembl(self, g) -> str | None:
        """Ensembl id of gene ``g`` known to the model (token AND median), else None."""
        g = str(g)
        cands = [g] if g.startswith(("ENSG", "ENSMUSG")) else []
        h = self.ortholog_map.get(g, g)
        for c in (h, g):
            e = self.sym.get(c)
            cands.append(e if e is not None else self.sym_upper.get(str(c).upper()))
        for e in cands:
            if e is not None and e in self.tok and e in self.med:
                return e
        return None

    def encode(self, X: np.ndarray, genes: list[str]):
        """X: raw counts (cells x genes).  Returns (token-id arrays in rank order, kept gene indices)."""
        seqs, _, keep = self.encode_with_positions(X, genes)
        return seqs, keep

    def encode_with_positions(self, X: np.ndarray, genes: list[str], panel: list[str] | None = None):
        """Rank-value encode every cell over ALL genes of ``X`` known to the model.

        X      : cells x genes, LINEAR scale (raw counts, TPM, ...) - see :func:`grnfm.data.preprocess.to_linear`
        genes  : the gene names of the columns of X (the whole transcriptome for real data)
        panel  : the genes to read out (default: ``genes``).  Panel genes unknown to the model are dropped.

        Returns (seqs, poss, keep): per cell the token ids in rank order (<cls>/<eos> included for V2), per token the
        index of its gene in the KEPT panel list (-1 = context gene outside the panel, -2 = special token), and
        ``keep`` = indices into ``panel`` of the kept panel genes.  Totals for the 10,000-count scaling are taken
        over all columns of X, as Geneformer uses the cell's total counts."""
        X = np.asarray(X, dtype=np.float64)
        ens = [self.ensembl(g) for g in genes]
        panel = list(genes) if panel is None else list(panel)
        gi = {}
        for i, g in enumerate(genes):
            gi.setdefault(g, i)
        # one column per Ensembl id: two genes can map to one id (mouse genes -> one human ortholog).  A panel gene
        # takes its id first (in panel order), every other id goes to its first gene; columns keep the gene order.
        owner = {}
        for g in panel:
            i = gi.get(g)
            if i is not None and ens[i] is not None:
                owner.setdefault(ens[i], i)
        for i, e in enumerate(ens):
            if e is not None:
                owner.setdefault(e, i)
        ctx = sorted(owner.values())
        ctx_set = set(ctx)
        keep = [j for j, g in enumerate(panel) if g in gi and gi[g] in ctx_set]
        panel_pos = np.full(len(genes), CONTEXT_POS, dtype=np.int64)
        for r, j in enumerate(keep):
            panel_pos[gi[panel[j]]] = r
        ctx = np.asarray(ctx, dtype=np.int64)
        ids = np.array([self.tok[ens[i]] for i in ctx], dtype=np.int64)
        med = np.array([self.med[ens[i]] for i in ctx], dtype=np.float64)
        Xk = X[:, ctx]
        tot = X.sum(1, keepdims=True)
        tot[tot == 0] = 1.0
        norm = Xk / tot * 1e4 / med[None, :]
        n_body = self.max_len - (2 if self.special else 0)
        seqs, poss = [], []
        for r in range(X.shape[0]):
            nz = np.flatnonzero(Xk[r] > 0)
            o = nz[np.argsort(-norm[r, nz], kind="stable")][:n_body]
            s, p = ids[o], panel_pos[ctx[o]]
            if self.special:
                s = np.concatenate([[self.cls_id], s, [self.eos_id]]).astype(np.int64)
                p = np.concatenate([[SPECIAL_POS], p, [SPECIAL_POS]]).astype(np.int64)
            seqs.append(s)
            poss.append(p)
        return seqs, poss, keep


def pad_sequences(seqs: list[np.ndarray], pad_id: int = PAD_ID):
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
    ids_t = torch.from_numpy(ids)
    return ids_t, (ids_t != pad_id).long()
