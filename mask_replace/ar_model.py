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


class VQEncoderProj(nn.Module):
    """PCA-base linear projection + zero-init nonlinear residual MLP (1024 -> d)."""

    def __init__(self, in_dim, vq_dim, hidden=1024):
        super().__init__()
        self.base = nn.Linear(in_dim, vq_dim, bias=True)
        self.res = nn.Sequential(
            nn.LayerNorm(vq_dim),
            nn.Linear(vq_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, vq_dim),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, x):
        z = self.base(x)
        return z + self.res(z)


class VQDecoderProj(nn.Module):
    """PCA-base linear deprojection + zero-init nonlinear residual MLP (d -> 1024)."""

    def __init__(self, vq_dim, out_dim, hidden=1024):
        super().__init__()
        self.base = nn.Linear(vq_dim, out_dim, bias=True)
        self.res = nn.Sequential(
            nn.LayerNorm(vq_dim),
            nn.Linear(vq_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, z):
        return self.base(z) + self.res(z)


def _get_runtime_proj(cb_meta, proj, device, enc=True):
    if enc:
        key = f"_runtime_enc_{str(device)}"
        if key in cb_meta:
            return cb_meta[key]
        mod = VQEncoderProj(int(proj["in_dim"]), int(proj["vq_dim"]),
                            int(proj.get("hidden", 1024))).to(device).float()
        mod.load_state_dict(proj["enc_state_dict"], strict=True)
        mod.eval()
        for q in mod.parameters():
            q.requires_grad_(False)
        cb_meta[key] = mod
        return mod
    key = f"_runtime_dec_{str(device)}"
    if key in cb_meta:
        return cb_meta[key]
    mod = VQDecoderProj(int(proj["vq_dim"]), int(proj["in_dim"]),
                        int(proj.get("hidden", 1024))).to(device).float()
    mod.load_state_dict(proj["dec_state_dict"], strict=True)
    mod.eval()
    for q in mod.parameters():
        q.requires_grad_(False)
    cb_meta[key] = mod
    return mod


def quantize_with_codebook(tokens, codebook, cb_meta=None, chunk=4096):
    """Quantize decoder-side continuous tokens to codebook indices.

    Supports direct codebook, linear low-dim projection, and nonlinear
    residual-PCA projection (projection['type'] == 'mlp_res').
    """
    if cb_meta and "projection" in cb_meta and "raw_centroids" in cb_meta:
        proj = cb_meta["projection"]
        dev = tokens.device
        raw = cb_meta["raw_centroids"].to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            if proj.get("type") == "mlp_res":
                enc = _get_runtime_proj(cb_meta, proj, dev, enc=True)
                z = enc(tokens.float())
            else:
                enc_w = proj["enc_weight"].to(device=dev, dtype=torch.float32)
                enc_b = proj["enc_bias"].to(device=dev, dtype=torch.float32)
                z = torch.nn.functional.linear(tokens.float(), enc_w, enc_b)
            return quantize_tokens(z, raw, chunk=chunk)
    return quantize_tokens(tokens, codebook, chunk=chunk)


def project_codebook_entries(codebook, cb_meta=None, device=None):
    """Return decoder-width [K,1024] entries (Q(E) for low-dim bottleneck)."""
    if cb_meta and "projection" in cb_meta and "raw_centroids" in cb_meta:
        proj = cb_meta["projection"]
        dev = device if device is not None else codebook.device
        raw = cb_meta["raw_centroids"].to(device=dev, dtype=torch.float32)
        if proj.get("type") == "mlp_res":
            dec = _get_runtime_proj(cb_meta, proj, dev, enc=False)
            with torch.no_grad():
                return dec(raw)
        return torch.nn.functional.linear(
            raw, proj["dec_weight"].float(), proj["dec_bias"].float())
    return codebook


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


def fit_kmeans(X, k=1024, iters=25, seed=0, device="cuda",
               chunk_tokens=4096, log_fn=None):
    """Simple full-batch Lloyd k-means on X [M,D] float32 on device."""
    from time import time
    t0 = time()
    m, d = X.shape
    k = min(k, m)
    g = torch.Generator(device="cpu").manual_seed(seed)
    init_idx = torch.randperm(m, generator=g)[:k].to(device)
    centroids = X[init_idx].clone()
    cb_norm = (centroids * centroids).sum(dim=1)
    assign = torch.empty(m, dtype=torch.long, device=device)
    for it in range(iters):
        for s in range(0, m, chunk_tokens):
            xb = X[s:s + chunk_tokens]
            xb_norm = (xb * xb).sum(dim=1, keepdim=True)
            dist = xb_norm + cb_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
            assign[s:s + chunk_tokens] = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, X)
        nonempty = counts > 0
        new_c = centroids.clone()
        new_c[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
        if (~nonempty).any():
            ridx = torch.randint(0, m, ((~nonempty).sum().item(),), device=device)
            new_c[~nonempty] = X[ridx]
        shift = float((new_c - centroids).norm(dim=1).mean().item())
        centroids = new_c
        cb_norm = (centroids * centroids).sum(dim=1)
        if log_fn is not None and (it == 0 or (it + 1) % 5 == 0 or it == iters - 1):
            log_fn(f"kmeans K={k} iter {it+1}/{iters} shift={shift:.5f} "
                   f"empty={(~nonempty).sum().item()} elapsed={time()-t0:.1f}s")
    mse_sum = 0.0
    n_eval = min(m, 262144)
    for s in range(0, n_eval, chunk_tokens):
        xb = X[s:s + chunk_tokens]
        xb_norm = (xb * xb).sum(dim=1, keepdim=True)
        dist = xb_norm + cb_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
        idx = dist.argmin(dim=1)
        mse_sum += float(((xb - centroids[idx]) ** 2).mean(dim=1).sum().item())
    recon_mse = mse_sum / n_eval
    token_var = float(X[:n_eval].var(dim=0).mean().item())
    return centroids.detach().cpu().float(), dict(
        k=int(k), dim=int(d), tokens=int(m), recon_mse=recon_mse,
        token_var=token_var, recon_rel=recon_mse / max(token_var, 1e-12))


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


def _select_topk_per_row(scores, allowed, k_rows):
    """For each row select up to k_rows[row] highest-score allowed positions."""
    n, l = scores.shape
    sel = torch.zeros_like(scores, dtype=torch.bool)
    for i in range(n):
        allowed_idx = torch.nonzero(allowed[i], as_tuple=False).reshape(-1)
        k = int(min(k_rows[i], allowed_idx.numel()))
        if k <= 0:
            continue
        vals = scores[i, allowed_idx]
        top = torch.topk(vals, k, largest=True, sorted=False).indices
        pick = allowed_idx[top]
        sel[i, pick] = True
    return sel


@torch.no_grad()
def rollout_set_by_set(predictor, latent, cond_x, codebook, gt_labels,
                       n_steps=8, k_transmit=0):
    """Set-by-set dynamic fill rollout.

    At each step all unrevealed slots get predictor distributions:
      - step < k_transmit: pick hardest (highest entropy) unrevealed slots,
        transmit their TRUE codebook labels, accumulate probability-coded bits;
      - step >= k_transmit: pick easiest/most confident (lowest entropy/highest
        max-prob) unrevealed slots, fill with argmax prediction (no bits).
    Both criteria are deterministic from shared context/predictions -> no
    position side info needed.

    Returns (filled_labels [N,L], revealed_all bool, bits [N], step_records).
    """
    device = latent.device
    predictor.eval()
    if latent.shape[0] != 1:
        # keep simple general loop via recursion per sample
        outs = []
        for i in range(latent.shape[0]):
            lab_i = gt_labels[i:i + 1]
            cur, rev, bits, recs = rollout_set_by_set(
                predictor, latent[i:i + 1], cond_x[i:i + 1], codebook,
                lab_i, n_steps=n_steps, k_transmit=k_transmit)
            outs.append((cur, rev, bits, recs))
        cur = torch.cat([x[0] for x in outs], dim=0)
        rev = torch.cat([x[1] for x in outs], dim=0)
        bits = torch.cat([x[2] for x in outs], dim=0)
        recs = [r for x in outs for r in x[3]]
        return cur, rev, bits, recs

    n, n_slots = gt_labels.shape
    cur_labels = torch.zeros_like(gt_labels)
    revealed = torch.zeros(n, n_slots, dtype=torch.bool, device=device)
    total_bits = torch.zeros(n, dtype=torch.float32, device=device)
    step_records = []
    steps_left = n_steps
    for t in range(n_steps):
        remaining = ~revealed
        rem_count = remaining.sum(dim=-1)
        if int(rem_count.max().item()) == 0:
            break
        logits = predictor(latent, cond_x, codebook,
                           labels=cur_labels, revealed_mask=revealed)
        probs = F.softmax(logits.float(), dim=-1)
        ent = entropy_from_logits(logits)
        k_rows = torch.clamp(
            torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
        if t < k_transmit:
            action = "transmit_hard"
            score = ent.masked_fill(~remaining, -1e9)
            sel = _select_topk_per_row(score, remaining, k_rows)
            step_bits = bits_from_logits(logits, gt_labels)
            for i in range(n):
                m = sel[i]
                if m.any():
                    total_bits[i] += step_bits[i, m].sum()
            cur_labels = torch.where(sel, gt_labels, cur_labels)
            revealed = revealed | sel
            rec = dict(step=t, action=action, n_filled=sel.sum(dim=1).tolist(),
                       bits=total_bits.detach().cpu().tolist())
        else:
            action = "generate_easy"
            conf = probs.max(dim=-1).values
            # lowest entropy = highest -entropy / confidence; choose best
            score = (-ent).masked_fill(~remaining, -1e9)
            sel = _select_topk_per_row(score, remaining, k_rows)
            pred = logits.argmax(dim=-1)
            cur_labels = torch.where(sel, pred, cur_labels)
            revealed = revealed | sel
            rec = dict(step=t, action=action, n_filled=sel.sum(dim=1).tolist(),
                       bits=total_bits.detach().cpu().tolist())
        step_records.append(rec)
        steps_left -= 1
    return cur_labels, revealed, total_bits, step_records

