#!/usr/bin/env python3
"""Shared model/utilities for decoder-side codebook set-by-set prediction."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_codebook(path, device="cpu"):
    data = torch.load(path, map_location="cpu")
    if isinstance(data, dict):
        centroids = data["centroids"]
        meta = {k: v for k, v in data.items() if k != "centroids"}
    else:
        centroids = data
        meta = {}
    return centroids.float().to(device), meta


def quantize_tokens(tokens, codebook, chunk=4096):
    """Nearest Euclidean codebook index for tokens [..., D] -> labels [...]."""
    d = tokens.shape[-1]
    flat = tokens.reshape(-1, d).float()
    cb = codebook.to(device=flat.device, dtype=torch.float32)
    cb_norm = (cb * cb).sum(dim=1)
    labels = torch.empty(flat.shape[0], dtype=torch.long, device=flat.device)
    with torch.no_grad():
        for s in range(0, flat.shape[0], chunk):
            x = flat[s:s + chunk]
            x_norm = (x * x).sum(dim=1, keepdim=True)
            dist = x_norm + cb_norm.unsqueeze(0) - 2.0 * (x @ cb.T)
            labels[s:s + chunk] = dist.argmin(dim=1)
    return labels.reshape(tokens.shape[:-1])


def entropy_from_logits(logits):
    probs = F.softmax(logits.float(), dim=-1)
    logp = F.log_softmax(logits.float(), dim=-1)
    return -(probs * logp).sum(dim=-1)


def bits_from_logits(logits, labels):
    logp = F.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
    return -picked / math.log(2.0)


class SelfAttentionBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio=2.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio=2.0):
        super().__init__()
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def forward(self, q, kv):
        qn = self.ln_q(q)
        kvn = self.ln_kv(kv)
        q = q + self.attn(qn, kvn, kvn, need_weights=False)[0]
        q = q + self.mlp(self.ln_mlp(q))
        return q


class CodebookSetPredictor(nn.Module):
    """Predict codebook distribution for mask slots.

    Query sequence: [latent(32), cond_x(256), slot_states(256)]
      - unrevealed slot state = mask_token + slot_pos
      - revealed slot state   = codebook[label] + slot_pos
    Key/value for cross-attention: shared codebook entries [K, width].
    Output: logits [N, 256, K] over codebook entries.
    """

    def __init__(self, width=1024, n_slots=256, n_latent=32, codebook_size=1024,
                 n_self_layers=2, n_cross_layers=1, n_heads=8, mlp_ratio=2.0):
        super().__init__()
        self.width = width
        self.n_slots = n_slots
        self.n_latent = n_latent
        self.codebook_size = codebook_size
        self.type_emb = nn.Parameter(torch.zeros(3, width))
        self.self_layers = nn.ModuleList([
            SelfAttentionBlock(width, n_heads, mlp_ratio)
            for _ in range(n_self_layers)
        ])
        self.cross_layers = nn.ModuleList([
            CrossAttentionBlock(width, n_heads, mlp_ratio)
            for _ in range(n_cross_layers)
        ])
        self.ln_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, codebook_size)
        self.register_buffer("slot_pos", torch.zeros(n_slots, width))
        self.register_buffer("mask_token", torch.zeros(width))

    def init_from_decoder(self, slot_pos, mask_token):
        with torch.no_grad():
            self.slot_pos.copy_(slot_pos.detach().float())
            self.mask_token.copy_(mask_token.detach().float().reshape(-1))

    def build_slot_tokens(self, codebook, labels=None, revealed_mask=None,
                          slot_tokens=None):
        if slot_tokens is not None:
            return slot_tokens
        if labels is None or revealed_mask is None:
            raise ValueError("need labels and revealed_mask when slot_tokens not given")
        pos = self.slot_pos.unsqueeze(0).to(dtype=codebook.dtype)
        n = labels.shape[0]
        mask_slot = (self.mask_token.to(dtype=codebook.dtype).view(1, 1, -1) + pos)
        mask_slot = mask_slot.expand(n, -1, -1)
        cb_slot = codebook[labels.to(codebook.device)].to(dtype=codebook.dtype) + pos
        return torch.where(revealed_mask.unsqueeze(-1), cb_slot, mask_slot)

    def forward(self, latent, cond_x, codebook, labels=None, revealed_mask=None,
                slot_tokens=None):
        codebook = codebook.to(device=latent.device, dtype=latent.dtype)
        slots = self.build_slot_tokens(
            codebook, labels=labels, revealed_mask=revealed_mask, slot_tokens=slot_tokens
        )
        te = self.type_emb.to(dtype=latent.dtype)
        q = torch.cat([
            latent + te[0].view(1, 1, -1),
            cond_x + te[1].view(1, 1, -1),
            slots + te[2].view(1, 1, -1),
        ], dim=1)
        for blk in self.self_layers:
            q = blk(q)
        slot_q = q[:, self.n_latent + cond_x.shape[1]:, :]
        n = latent.shape[0]
        kv = codebook.unsqueeze(0).expand(n, -1, -1)
        for blk in self.cross_layers:
            slot_q = blk(slot_q, kv)
        logits = self.head(self.ln_out(slot_q))
        return logits


def build_predictor_inputs(decoder, item, device):
    """Compute latent tokens [N,32,W] and cond_x [N,256,W] from cached item."""
    z = item["z"].to(device=device, dtype=torch.float32)
    n, c, h, w = z.shape
    x = z.reshape(n, c * h, w).permute(0, 2, 1)
    latent = decoder.decoder_embed(x)
    latent = latent + decoder.latent_token_positional_embedding[:w].to(
        device=latent.device, dtype=latent.dtype)
    cond = {}
    for k, v in item["cond"].items():
        cond[k] = v.to(device=device, dtype=torch.float32) if torch.is_tensor(v) else v
    cond_x = decoder.apply_feature_adaptor(cond, item["fa_idx"], item["stack_shape"])
    cond_x = cond_x.to(device=device, dtype=torch.float32)
    return latent.float(), cond_x.float()
