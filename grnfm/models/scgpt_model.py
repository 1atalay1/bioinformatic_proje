"""scGPT-style transformer (Cui et al., Nature Methods 2024) in plain PyTorch.

Architecture and *parameter names* follow the official ``scgpt.model.TransformerModel`` (flash-attention variant):

    encoder.embedding / encoder.enc_norm                 gene-token embedding (+ LayerNorm)
    value_encoder.linear1 / linear2 / norm               continuous expression-value encoder
    bn                                                   BatchNorm1d(d_model, eps=6.1e-5) on the summed embedding
    transformer_encoder.layers.N.self_attn.Wqkv/out_proj fused QKV attention (post-norm Transformer layers)
    transformer_encoder.layers.N.linear1/linear2/norm1/norm2
    decoder.fc.{0,2,4}                                   expression decoder (MLP -> scalar)

so a checkpoint released by the scGPT authors (``best_model.pt`` + ``args.json`` + ``vocab.json``) can be loaded
with :func:`load_official_scgpt`.  Unlike the flash-attn kernel used by the official code, this implementation
can return the attention matrices, which is exactly what GRN extraction needs.

Pre-training objective: *masked value prediction* -- a random subset of the genes of a cell has its expression
value hidden (``mask_value``) and the model predicts the values of the hidden genes from the visible ones.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_VALUE = -2.0
MASK_VALUE = -1.0


class GeneEncoder(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        return self.enc_norm(self.embedding(x))


class ContinuousValueEncoder(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_value=512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_value = max_value

    def forward(self, x):
        x = torch.clamp(x.unsqueeze(-1), max=self.max_value)
        x = self.linear2(self.activation(self.linear1(x)))
        return self.dropout(self.norm(x))


class SelfAttention(nn.Module):
    """Fused-QKV multi-head self attention ('b s (three h d)' layout as in flash-attn's MHA)."""

    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead, self.dh = nhead, d_model // nhead
        self.Wqkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def qkv(self, x):
        B, L, _ = x.shape
        q, k, v = self.Wqkv(x).view(B, L, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)   # each (B,H,L,dh)
        return q, k, v

    def forward(self, x, key_padding_mask=None, need_weights=False):
        q, k, v = self.qkv(x)
        B, H, L, _ = q.shape
        bias = None
        if key_padding_mask is not None:                       # True = padding
            bias = torch.zeros(B, 1, 1, L, dtype=q.dtype, device=q.device).masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        if need_weights:
            att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            if bias is not None:
                att = att + bias
            att = att.softmax(-1)
            out = att @ v
        else:
            att = None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, H * self.dh)
        return self.out_proj(out), att


class EncoderLayer(nn.Module):
    """Post-norm Transformer layer (``pre_norm=False``, the setting of the released scGPT checkpoints)."""

    def __init__(self, d_model, nhead, d_hid, dropout=0.1, pre_norm=False):
        super().__init__()
        self.self_attn = SelfAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, d_hid)
        self.linear2 = nn.Linear(d_hid, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(self, x, key_padding_mask=None, need_weights=False):
        if self.pre_norm:
            a, att = self.self_attn(self.norm1(x), key_padding_mask, need_weights)
            x = x + self.dropout1(a)
            x = x + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(self.norm2(x))))))
        else:
            a, att = self.self_attn(x, key_padding_mask, need_weights)
            x = self.norm1(x + self.dropout1(a))
            x = self.norm2(x + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(x))))))
        return x, att


class TransformerStack(nn.Module):
    def __init__(self, d_model, nhead, d_hid, nlayers, dropout, pre_norm=False):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, nhead, d_hid, dropout, pre_norm) for _ in range(nlayers)])


class ExprDecoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_model, d_model), nn.LeakyReLU(), nn.Linear(d_model, d_model),
                                nn.LeakyReLU(), nn.Linear(d_model, 1))

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class ScGPT(nn.Module):
    """scGPT-style model.  ``mini`` instances (d_model=64, 2-3 layers) are used when no checkpoint is available."""

    def __init__(self, ntoken, d_model=64, nhead=4, d_hid=128, nlayers=2, dropout=0.1, pad_id=0, pre_norm=False,
                 n_bins=51, use_bn=True):
        super().__init__()
        self.cfg = dict(ntoken=ntoken, d_model=d_model, nhead=nhead, d_hid=d_hid, nlayers=nlayers, dropout=dropout,
                        pad_id=pad_id, pre_norm=pre_norm, n_bins=n_bins, use_bn=use_bn)
        self.d_model, self.pad_id, self.n_bins = d_model, pad_id, n_bins
        self.encoder = GeneEncoder(ntoken, d_model, padding_idx=pad_id)
        self.value_encoder = ContinuousValueEncoder(d_model, dropout)
        self.bn = nn.BatchNorm1d(d_model, eps=6.1e-5) if use_bn else None   # absent in the released whole-human model
        self.transformer_encoder = TransformerStack(d_model, nhead, d_hid, nlayers, dropout, pre_norm)
        self.decoder = ExprDecoder(d_model)

    def embed(self, gene_ids, values):
        x = self.encoder(gene_ids) + self.value_encoder(values)
        return x if self.bn is None else self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)

    def forward(self, gene_ids, values, return_attn=False, return_hidden=False):
        """gene_ids, values: (B, L).  Padding positions carry ``pad_id``.  Returns dict(pred, hidden[, attn])."""
        pad = gene_ids.eq(self.pad_id)
        x = self.embed(gene_ids, values)
        attns = []
        for layer in self.transformer_encoder.layers:
            x, a = layer(x, pad, need_weights=return_attn)
            if return_attn:
                attns.append(a)
        out = dict(pred=self.decoder(x))
        if return_hidden:
            out["hidden"] = x
        if return_attn:
            out["attn"] = torch.stack(attns, 1)                 # (B, layers, heads, L, L)
        return out


def masked_mse(pred, target, mask):
    m = mask.float()
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp(min=1.0)


# --------------------------------------------------------------------------- official checkpoints
def load_official_scgpt(model_dir: str, device: str = "cpu"):
    """Load a checkpoint of the official scGPT release (e.g. 'whole-human', 'brain', 'blood').

    ``model_dir`` must contain ``args.json``, ``vocab.json`` and ``best_model.pt`` (from the scGPT GitHub page;
    scripts/download_real_data.py fetches the whole-human model).  Returns (model, vocab dict token->id, n_bins)."""
    args = json.load(open(os.path.join(model_dir, "args.json")))
    vocab = json.load(open(os.path.join(model_dir, "vocab.json")))
    if args.get("input_emb_style", "continuous") != "continuous":
        raise NotImplementedError("only the 'continuous' value encoder of the released scGPT checkpoints is implemented")
    ckpt = os.path.join(model_dir, "best_model.pt")
    try:                                         # plain state dict of tensors: safe loading (default in torch >= 2.6)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:                            # checkpoint that pickles other objects (only for trusted files)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    model = ScGPT(ntoken=len(vocab), d_model=args["embsize"], nhead=args["nheads"], d_hid=args["d_hid"],
                  nlayers=args["nlayers"], dropout=args.get("dropout", 0.2), pad_id=vocab.get("<pad>", 0),
                  pre_norm=bool(args.get("pre_norm", False)), n_bins=args.get("n_bins", 51),
                  use_bn=any(k.startswith("bn.") for k in state))
    # official files wrap flash-attn parameters as '...self_attn.Wqkv.*' / '...self_attn.out_proj.*' (same names here);
    # torch's nn.TransformerEncoderLayer checkpoints use 'in_proj_weight' instead -> convert
    conv = {}
    for k, v in state.items():
        if k.endswith("self_attn.in_proj_weight"):
            conv[k.replace("in_proj_weight", "Wqkv.weight")] = v
        elif k.endswith("self_attn.in_proj_bias"):
            conv[k.replace("in_proj_bias", "Wqkv.bias")] = v
        else:
            conv[k] = v
    own = model.state_dict()
    keep = {k: v for k, v in conv.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in keep]
    model.load_state_dict(keep, strict=False)
    # checkpoint parts this read-out does not use (e.g. mvc_decoder / cls_decoder heads) - for the run log
    model.unused_checkpoint_keys = sorted(k for k in conv if k not in keep)
    return model.to(device), vocab, model.n_bins, missing
