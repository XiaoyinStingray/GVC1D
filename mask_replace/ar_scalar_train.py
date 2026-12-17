#!/usr/bin/env python3
"""Stage1/Stage2 predictor for scalar-quantized PCA extra tokens.

Adapts the original set-by-set AR idea to the new channel:
- frozen QADA decoder/adapter + train PCA + delta=1.6 scalar quantization
- predictor outputs per-slot factorized categorical distribution over d PCA bins
- slot states: mask_token+pos (unrevealed) or Q_PCA(q)+pos (revealed)
- Stage1: masked token prediction (CE / bits per token)
- Stage2: set-by-set rollout training (hard transmit, easy generate)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test

from mask_replace.run import (
    DEFAULT_CKPT, DEFAULT_OUT, log, Recorder, compute_metrics,
    decode_with_mask_transform, make_selection,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder, build_items_from_files,
)
from mask_replace.ar_cache import load_or_build_items
from mask_replace.ar_model import (
    SelfAttentionBlock, build_predictor_inputs, _select_topk_per_row,
)


class ScalarSetPredictor(nn.Module):
    def __init__(self, width=1024, n_slots=256, n_latent=32, vq_dim=64,
                 max_bins=20, n_self_layers=4, n_heads=8, mlp_ratio=2.0):
        super().__init__()
        self.width = width
        self.n_slots = n_slots
        self.n_latent = n_latent
        self.vq_dim = vq_dim
        self.max_bins = max_bins
        self.type_emb = nn.Parameter(torch.zeros(3, width))
        self.self_layers = nn.ModuleList([
            SelfAttentionBlock(width, n_heads, mlp_ratio)
            for _ in range(n_self_layers)
        ])
        self.ln_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, vq_dim * max_bins)
        self.register_buffer("slot_pos", torch.zeros(n_slots, width))
        self.register_buffer("mask_token", torch.zeros(width))
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("VdT", torch.zeros(vq_dim, width))
        self.register_buffer("st", torch.ones(vq_dim))
        self.register_buffer("delta", torch.tensor(1.0))
        self.register_buffer("lo", torch.zeros(vq_dim, dtype=torch.long))
        self.register_buffer("nbins", torch.ones(vq_dim, dtype=torch.long))
        self.register_buffer("valid_mask", torch.ones(vq_dim, max_bins, dtype=torch.bool))
        self.use_checkpoint = False

    def init_from_decoder(self, slot_pos, mask_token, mu, Vd, st, delta, lo, hi):
        with torch.no_grad():
            self.slot_pos.copy_(slot_pos.detach().float())
            self.mask_token.copy_(mask_token.detach().float().reshape(-1))
            self.mu.copy_(mu.detach().float().reshape(-1))
            self.VdT.copy_(Vd.detach().float().T)  # [d, width]
            self.st.copy_(st.detach().float().reshape(-1))
            self.delta.fill_(float(delta))
            lo_t = torch.as_tensor(lo, dtype=torch.long)
            hi_t = torch.as_tensor(hi, dtype=torch.long)
            nb = (hi_t - lo_t + 1).clamp_min(1)
            self.lo.copy_(lo_t)
            self.nbins.copy_(nb.to(torch.long))
            vm = torch.arange(self.max_bins).unsqueeze(0) < nb.unsqueeze(1)
            self.valid_mask.copy_(vm)

    def reconstruct(self, q):
        """q: long/int [B,L,d] -> x_hat [B,L,width] float32."""
        qf = q.to(dtype=torch.float32)
        zq = qf * self.delta * self.st.view(1, 1, -1)
        return zq @ self.VdT + self.mu.view(1, 1, -1)

    def q_to_bins(self, q):
        idx = q.long() - self.lo.view(1, 1, -1)
        maxb = (self.nbins.view(1, 1, -1) - 1).expand_as(idx)
        return torch.minimum(idx.clamp_min(0), maxb)

    def forward(self, latent, cond_x, q_labels, revealed_mask):
        device = latent.device
        dtype = latent.dtype
        q = q_labels.to(device=device, dtype=torch.float32)
        xq = self.reconstruct(q).to(dtype=dtype)
        return self.forward_with_slots(latent, cond_x, xq, revealed_mask)

    def forward_with_slots(self, latent, cond_x, slot_x, revealed_mask, return_hidden=False):
        dtype = latent.dtype
        pos = self.slot_pos.unsqueeze(0).to(dtype=dtype)
        mask_slot = self.mask_token.view(1, 1, -1).to(dtype=dtype) + pos
        rev_slot = slot_x.to(dtype=dtype) + pos
        slots = torch.where(revealed_mask.unsqueeze(-1), rev_slot, mask_slot)
        te = self.type_emb.to(dtype=dtype)
        qseq = torch.cat([
            latent + te[0].view(1, 1, -1),
            cond_x + te[1].view(1, 1, -1),
            slots + te[2].view(1, 1, -1),
        ], dim=1)
        use_ckpt = bool(getattr(self, "use_checkpoint", False)) and torch.is_grad_enabled()
        for blk in self.self_layers:
            if use_ckpt:
                from torch.utils.checkpoint import checkpoint as _ckpt
                qseq = _ckpt(blk, qseq, use_reentrant=False)
            else:
                qseq = blk(qseq)
        slot_q = qseq[:, self.n_latent + cond_x.shape[1]:, :]
        logits = self.head(self.ln_out(slot_q))
        B, L, _ = logits.shape
        logits = logits.view(B, L, self.vq_dim, self.max_bins)
        if return_hidden:
            return logits, slot_q
        return logits

    def q_soft(self, logits):
        l = self.masked_logits(logits).float()
        p = F.softmax(l, dim=-1)
        bins = torch.arange(self.max_bins, device=logits.device, dtype=torch.float32)
        qvals = self.lo.view(1, 1, -1, 1).float() + bins.view(1, 1, 1, -1)
        return (p * qvals).sum(dim=-1)

    def masked_logits(self, logits):
        vm = self.valid_mask.view(1, 1, self.vq_dim, self.max_bins)
        return logits.masked_fill(~vm, -1e9)

    def nll_entropy_bits(self, logits, q_labels):
        """Returns (bits_per_slot [B,L], entropy_bits_per_slot [B,L])."""
        l = self.masked_logits(logits)
        logp = F.log_softmax(l.float(), dim=-1)
        p = logp.exp()
        ent = -(p * logp).sum(dim=-1)  # nats per dim
        bins = self.q_to_bins(q_labels)
        nll = -logp.gather(-1, bins.unsqueeze(-1)).squeeze(-1)
        bits = nll.sum(dim=-1) / math.log(2.0)
        ent_bits = ent.sum(dim=-1) / math.log(2.0)
        return bits, ent_bits

    @torch.no_grad()
    def argmax_q(self, logits):
        l = self.masked_logits(logits)
        idx = l.argmax(dim=-1)
        return idx + self.lo.view(1, 1, -1)


def precompute_q(adapter, items, mu, Vd, st, delta, lo_t, hi_t, device, role, log_fn, batch=64):
    n = len(items)
    d = Vd.shape[1]
    out = torch.empty(n, 256, d, dtype=torch.int8)
    n_clip = 0
    t0 = time.time()
    with torch.no_grad():
        for bi in range(0, n, batch):
            batch_it = items[bi:bi + batch]
            enc = torch.cat([it["enc_tokens"].to(device, dtype=torch.float32) for it in batch_it], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            z = ((x - mu) @ Vd) / st
            q = torch.round(z / delta).to(torch.long)
            lo_dev = lo_t.to(device).view(1, d)
            hi_dev = hi_t.to(device).view(1, d)
            n_clip += int(((q < lo_dev) | (q > hi_dev)).sum().item())
            q = torch.clamp(q, lo_dev, hi_dev).to(torch.int8)
            q = q.reshape(len(batch_it), 256, d).cpu()
            out[bi:bi + len(batch_it)] = q
            if bi == 0 or (bi // batch + 1) % 16 == 0:
                log_fn(f"precompute_q {role} {min(bi + batch, n)}/{n} elapsed={time.time()-t0:.1f}s")
    log_fn(f"precompute_q {role} done {n} items clipped_values={n_clip} elapsed={time.time()-t0:.1f}s")
    return out


def eval_stage1_stats(args, decoder, predictor, items, q_val, val_indices,
                      rec, probe_name, max_items=32,
                      reveal_ratios=(0.0, 0.25, 0.5, 0.75)):
    if not items:
        return []
    device = args.device
    predictor.eval()
    rows = []
    with torch.no_grad():
        for ii in range(min(max_items, len(items))):
            item = items[ii]
            idx = val_indices[ii]
            q = q_val[idx:idx + 1].to(device=device, dtype=torch.float32)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            n_slots = q.shape[1]
            for rr in reveal_ratios:
                k = int(round(rr * n_slots))
                k = min(k, n_slots - 1)
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + ii * 97 + int(rr * 1000))
                rev = torch.zeros(n_slots, dtype=torch.bool)
                if k > 0:
                    rev[torch.randperm(n_slots, generator=g)[:k]] = True
                rev = rev.unsqueeze(0).to(device)
                logits = predictor(latent, cond_x, q, rev)
                bits, ent = predictor.nll_entropy_bits(logits, q)
                masked = ~rev
                bins_pred = predictor.masked_logits(logits).argmax(dim=-1)
                acc = (bins_pred[masked] == predictor.q_to_bins(q)[masked]).float().mean().item()
                rows.append(dict(probe=probe_name, item=ii, reveal=float(rr),
                                 bits_per_token=float(bits[masked].mean().item()),
                                 entropy_bits=float(ent[masked].mean().item()),
                                 acc=acc))
                rec.add(probe=probe_name, item=ii, reveal=float(rr),
                        bits_per_token=float(bits[masked].mean().item()),
                        entropy_bits=float(ent[masked].mean().item()), acc=acc)
    for rr in reveal_ratios:
        sub = [r for r in rows if r["reveal"] == float(rr)]
        if sub:
            log(f"{probe_name} reveal={rr:.2f} bits={np.mean([r['bits_per_token'] for r in sub]):.2f} "
                f"ent={np.mean([r['entropy_bits'] for r in sub]):.2f} "
                f"acc={np.mean([r['acc'] for r in sub]):.3f}")
    return rows


def eval_selection(args, model, metric, decoder, predictor, items, q_val, val_indices,
                   rec, probe_name, p_values, max_items=32, modes=("random", "hard_entropy", "easy_entropy")):
    if not items:
        return []
    device = args.device
    predictor.eval()
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    rows = []
    with torch.no_grad():
        for ii in range(min(max_items, len(items))):
            item = items[ii]
            idx = val_indices[ii]
            q = q_val[idx:idx + 1].to(device=device, dtype=torch.float32)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            rev_none = torch.zeros(1, n_slots, dtype=torch.bool, device=device)
            logits = predictor(latent, cond_x, q, rev_none)
            bits, ent = predictor.nll_entropy_bits(logits, q)
            repl = (predictor.reconstruct(q) + pos.unsqueeze(0)).to(dtype=dec_dtype)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            for pval in p_values:
                for mode in modes:
                    if mode == "random":
                        sel = make_selection(1, grid, pval, seed=args.seed + 1000 + ii).to(device)
                    elif mode == "hard_entropy":
                        sel = _select_topk_per_row(ent, torch.ones_like(ent, dtype=torch.bool), torch.tensor([int(round(pval * n_slots))], device=device))
                    elif mode == "easy_entropy":
                        sel = _select_topk_per_row(-ent, torch.ones_like(ent, dtype=torch.bool), torch.tensor([int(round(pval * n_slots))], device=device))
                    elif mode == "hard_nll":
                        sel = _select_topk_per_row(bits, torch.ones_like(bits, dtype=torch.bool), torch.tensor([int(round(pval * n_slots))], device=device))
                    else:
                        raise ValueError(mode)
                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1), repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    row = dict(probe=probe_name, select_mode=mode, item=ii, p=float(pval),
                               lpips=m["lpips"], dists=m["dists"])
                    base = item.get("baseline_metrics", None)
                    if base is not None:
                        row.update(lpips_before=base["lpips"], dists_before=base["dists"])
                    rec.add(**row); rows.append(row)
    for mode in modes:
        for pval in p_values:
            sub = [r for r in rows if r["select_mode"] == mode and r["p"] == float(pval)]
            if sub:
                log(f"{probe_name} mode={mode} p={pval:.4f} n={len(sub)} "
                    f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                    f"dists={np.mean([r['dists'] for r in sub]):.5f}")
    return rows


@torch.no_grad()
def rollout_scalar(predictor, latent, cond_x, q_gt, n_steps, k_transmit):
    device = latent.device
    predictor.eval()
    q_gt = q_gt.to(device=device, dtype=torch.float32)
    cur_q = torch.zeros_like(q_gt)
    revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=device)
    total_bits = torch.zeros(1, device=device)
    step_recs = []
    steps_left = n_steps
    for t in range(n_steps):
        remaining = ~revealed
        rem_count = remaining.sum(dim=-1)
        if int(rem_count.max().item()) == 0:
            break
        logits = predictor(latent, cond_x, cur_q, revealed)
        bits, ent = predictor.nll_entropy_bits(logits, q_gt)
        k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
        if t < k_transmit:
            action = "transmit_hard"
            score = ent.masked_fill(~remaining, -1e9)
            sel = _select_topk_per_row(score, remaining, k_rows)
            total_bits += bits[sel].sum()
            cur_q = torch.where(sel.unsqueeze(-1), q_gt, cur_q)
            revealed = revealed | sel
        else:
            action = "generate_easy"
            score = (-ent).masked_fill(~remaining, -1e9)
            sel = _select_topk_per_row(score, remaining, k_rows)
            pred_q = predictor.argmax_q(logits).to(torch.float32)
            cur_q = torch.where(sel.unsqueeze(-1), pred_q, cur_q)
            revealed = revealed | sel
        step_recs.append(dict(step=t, action=action, n_filled=int(sel.sum().item()),
                              bits=float(total_bits.item())))
        steps_left -= 1
    return cur_q, revealed, total_bits, step_recs


def eval_set_scalar(args, model, metric, decoder, predictor, items, q_val, val_indices,
                    rec, probe_name, n_steps, k_values, max_items=6):
    if not items or n_steps <= 0:
        return []
    device = args.device
    predictor.eval()
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    rows = []
    with torch.no_grad():
        for ii in range(min(max_items, len(items))):
            item = items[ii]
            idx = val_indices[ii]
            q_gt = q_val[idx:idx + 1].to(device=device, dtype=torch.float32)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            for kv in k_values:
                if kv < 0 or kv > n_steps:
                    continue
                cur_q, revealed, bits, step_recs = rollout_scalar(
                    predictor, latent, cond_x, q_gt, n_steps=n_steps, k_transmit=kv)
                repl = (predictor.reconstruct(cur_q) + pos.unsqueeze(0)).to(dtype=dec_dtype)
                def tf(mask_in, repl=repl):
                    return repl.to(dtype=mask_in.dtype)
                pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                n_trans = sum(sr["n_filled"] for sr in step_recs if sr["action"] == "transmit_hard")
                acc = float((cur_q.long() == q_gt.long()).float().mean().item())
                row = dict(probe=probe_name, item=ii, n_steps=n_steps, k_transmit=int(kv),
                           transmitted_tokens=int(n_trans), bits_total=float(bits.item()),
                           bits_per_transmitted=float(bits.item()) / max(1, n_trans),
                           token_acc=acc, lpips=m["lpips"], dists=m["dists"])
                base = item.get("baseline_metrics", None)
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"])
                rec.add(**row); rows.append(row)
                log(f"{probe_name} K={kv}/{n_steps} bits={row['bits_total']:.1f} "
                    f"trans={n_trans} tok_acc={acc:.3f} lpips={m['lpips']:.5f} "
                    f"dists={m['dists']:.5f}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--tag", default="scalar_ar_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qada_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/qada_29100_step10000.pt")
    p.add_argument("--artifact", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--tables", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/scalar_entropy_tables_scalar_bs_v1.pt")
    p.add_argument("--delta", type=float, default=1.6)
    p.add_argument("--vq_dim", type=int, default=64)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--self_layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--reveal_min", type=float, default=0.0)
    p.add_argument("--reveal_max", type=float, default=0.9)
    p.add_argument("--stage2_steps", type=int, default=4000)
    p.add_argument("--stage2_lr", type=float, default=1e-4)
    p.add_argument("--stage2_warmup_steps", type=int, default=200)
    p.add_argument("--stage2_set_steps", type=int, default=8)
    p.add_argument("--stage2_k_min", type=int, default=0)
    p.add_argument("--stage2_k_max", type=int, default=-1)
    p.add_argument("--stage2_min_tf_prob", type=float, default=0.5)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--val_eval_items", type=int, default=32)
    p.add_argument("--val_stats_items", type=int, default=24)
    p.add_argument("--eval_p", nargs="+", type=float, default=[0.125, 0.25, 0.5])
    p.add_argument("--eval_set_steps", type=int, default=8)
    p.add_argument("--eval_set_k", nargs="+", type=int, default=[0, 2, 4, 8])
    p.add_argument("--eval_set_items", type=int, default=6)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    p.add_argument("--save_at_milestones", type=int, default=1)
    p.add_argument("--use_cache", type=int, default=1)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    for sub in ("results", "logs", "ar"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for q in model.parameters(): q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters(): q.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "ar_scalar", args.tag)
    all_eval_rows = []
    all_set_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                          metric, rec, build_items_from_files)
        val_items = load_or_build_items(args, val_files, "val", model, dlf,
                                        metric, rec, build_items_from_files)
        dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

        decoder = model.decoder; decoder.float()
        qck = torch.load(args.qada_ckpt, map_location="cpu")
        decoder.load_state_dict(qck["decoder_state_dict"], strict=True)
        ca = qck.get("args", {}) if isinstance(qck.get("args", {}), dict) else {}
        adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                              hidden=int(ca.get("adapter_hidden", 2048)),
                              grid=decoder.grid_size,
                              use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
        adapter.load_state_dict(qck["adapter_state_dict"], strict=True)
        adapter.eval()
        for q in adapter.parameters(): q.requires_grad_(False)
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False
        log(f"loaded QADA decoder+adapter from {args.qada_ckpt} step={qck.get('step','?')}")

        art = torch.load(args.artifact, map_location="cpu", weights_only=False)
        mu = art["mu"].to(args.device).float()
        V = art["V"].to(args.device).float()
        evals = art["evals"].to(args.device).float()
        st_full = evals.clamp_min(1e-12).sqrt()
        d = min(args.vq_dim, V.shape[1])
        Vd = V[:, :d].contiguous(); st = st_full[:d].contiguous()
        tab_data = torch.load(args.tables, map_location="cpu", weights_only=False)["tables"][str(args.delta)]
        lo_list = list(tab_data["lo"]); hi_list = list(tab_data["hi"])
        if len(lo_list) != d:
            raise RuntimeError(f"tables dim {len(lo_list)} != vq_dim {d}")
        lo_t = torch.tensor(lo_list, dtype=torch.long)
        hi_t = torch.tensor(hi_list, dtype=torch.long)
        max_bins = int((hi_t - lo_t + 1).max().item())
        log(f"artifact d={d} delta={args.delta} table max_bins={max_bins}")

        q_train = precompute_q(adapter, train_items, mu, Vd, st, args.delta,
                               lo_t, hi_t, args.device, "train", log)
        val_idx_all = list(range(len(val_items)))
        q_val = precompute_q(adapter, val_items, mu, Vd, st, args.delta,
                             lo_t, hi_t, args.device, "val", log)
        # keep only val_idx mapping 0..N-1
        val_indices = list(range(len(val_items)))

        predictor = ScalarSetPredictor(
            width=decoder.width, n_slots=decoder.grid_size ** 2,
            n_latent=32, vq_dim=d, max_bins=max_bins,
            n_self_layers=args.self_layers, n_heads=args.heads,
            mlp_ratio=args.mlp_ratio,
        ).to(args.device).float()
        predictor.init_from_decoder(
            decoder.positional_embedding[1:1 + decoder.grid_size ** 2].detach(),
            decoder.mask_token.detach(), mu, Vd, st, args.delta, lo_list, hi_list)
        n_par = sum(p.numel() for p in predictor.parameters())
        log(f"predictor params={n_par/1e6:.2f}M self_layers={args.self_layers} heads={args.heads}")

        def make_lr_lambda(total_steps, warmup_steps):
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return lr_lambda

        # ---------------- Stage 1 ----------------
        if args.steps > 0:
            predictor.train()
            opt = torch.optim.AdamW(predictor.parameters(), lr=args.lr,
                                    weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(args.steps, args.warmup_steps))
            milestones = sorted(set([max(1, args.steps // 4), max(1, args.steps // 2), args.steps]))
            log(f"stage1 start steps={args.steps} milestones={milestones} "
                f"N_train={len(train_items)} N_val={len(val_items)}")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.steps + 1):
                idx = random.randrange(len(train_items))
                it = train_items[idx]
                q = q_train[idx:idx + 1].to(args.device, dtype=torch.float32)
                n_slots = q.shape[1]
                p_rev = random.uniform(args.reveal_min, args.reveal_max)
                k_rev = int(round(p_rev * n_slots))
                k_rev = max(0, min(n_slots - 1, k_rev))
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + step)
                rev = torch.zeros(n_slots, dtype=torch.bool)
                if k_rev > 0:
                    rev[torch.randperm(n_slots, generator=g)[:k_rev]] = True
                rev = rev.unsqueeze(0).to(args.device)
                latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                logits = predictor(latent, cond_x, q, rev)
                bits, ent = predictor.nll_entropy_bits(logits, q)
                masked = ~rev
                loss = bits[masked].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt.step(); sched.step()
                lv = float(loss.detach().item())
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    with torch.no_grad():
                        bins_pred = predictor.masked_logits(logits).argmax(dim=-1)
                        acc = (bins_pred[masked] == predictor.q_to_bins(q)[masked]).float().mean().item()
                        ent_m = ent[masked].mean().item()
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s1 step {step}/{args.steps} bits/tok={lv:.2f} avg={recent:.2f} "
                        f"ent={ent_m:.2f} acc={acc:.3f} reveal={k_rev/n_slots:.2f} "
                        f"lr={opt.param_groups[0]['lr']:.2e} gd={gn:.2f} mem={mem:.2f}G "
                        f"elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="s1_step", step=step, bits_per_token=lv, bits_avg=recent,
                            entropy=ent_m, acc=acc, reveal_frac=k_rev / n_slots,
                            lr=opt.param_groups[0]["lr"], grad=gn, mem_gb=mem,
                            elapsed_s=time.time() - t0)
                if step in milestones:
                    if args.save_at_milestones:
                        ck = out_root / "ar" / f"pred_scalar_{args.tag}_s1_step{step}.pt"
                        torch.save(dict(step=step,
                                        predictor_state_dict={k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                                        args=vars(args), qada_ckpt=args.qada_ckpt,
                                        artifact=args.artifact, tables=args.tables,
                                        delta=args.delta), ck)
                        log(f"s1 milestone ckpt saved {ck}")
                    if args.eval_at_milestones and val_items:
                        rows = eval_stage1_stats(args, decoder, predictor, val_items, q_val,
                                                 val_indices, rec, f"s1step{step}_stats",
                                                 max_items=args.val_stats_items)
                        all_eval_rows.extend(rows)
                        rows = eval_selection(args, model, metric, decoder, predictor,
                                              val_items, q_val, val_indices, rec,
                                              f"s1step{step}_sel", args.eval_p,
                                              max_items=args.val_eval_items)
                        all_eval_rows.extend(rows)
                        predictor.train()

        # ---------------- Stage 2 ----------------
        if args.stage2_steps > 0:
            predictor.train()
            opt2 = torch.optim.AdamW(predictor.parameters(), lr=args.stage2_lr,
                                     weight_decay=args.weight_decay)
            sched2 = torch.optim.lr_scheduler.LambdaLR(
                opt2, make_lr_lambda(args.stage2_steps, args.stage2_warmup_steps))
            milestones2 = sorted(set([max(1, args.stage2_steps // 4),
                                      max(1, args.stage2_steps // 2), args.stage2_steps]))
            n_steps = args.stage2_set_steps
            log(f"stage2 start steps={args.stage2_steps} milestones={milestones2} "
                f"set_steps={n_steps} k=[{args.stage2_k_min},{args.stage2_k_max}] "
                f"min_tf={args.stage2_min_tf_prob}")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.stage2_steps + 1):
                idx = random.randrange(len(train_items))
                it = train_items[idx]
                q_gt = q_train[idx:idx + 1].to(args.device, dtype=torch.float32)
                n_slots = q_gt.shape[1]
                latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                kmax = n_steps if args.stage2_k_max < 0 else min(n_steps, args.stage2_k_max)
                kmin = max(0, min(kmax, args.stage2_k_min))
                k_transmit = random.randint(kmin, kmax)
                tf_prob = 1.0 - (1.0 - args.stage2_min_tf_prob) * min(1.0, float(step) / max(1, args.stage2_steps))
                opt2.zero_grad(set_to_none=True)
                cur_q = torch.zeros_like(q_gt)
                revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=args.device)
                steps_left = n_steps
                total_bits = 0.0
                total_count = 0
                total_correct = 0.0
                total_coord = 0
                for t in range(n_steps):
                    remaining = ~revealed
                    rem_count = remaining.sum(dim=-1)
                    if int(rem_count.max().item()) == 0:
                        break
                    logits = predictor(latent, cond_x, cur_q, revealed)
                    bits, ent = predictor.nll_entropy_bits(logits, q_gt)
                    with torch.no_grad():
                        k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                        if t < k_transmit:
                            score = ent.masked_fill(~remaining, -1e9)
                        else:
                            score = (-ent).masked_fill(~remaining, -1e9)
                        sel = _select_topk_per_row(score, remaining, k_rows)
                    loss_t = bits[sel].sum() / float(n_slots)
                    total_bits += float(bits[sel].sum().detach().item())
                    total_count += int(sel.sum().item())
                    with torch.no_grad():
                        bins_pred = predictor.masked_logits(logits).argmax(dim=-1)
                        total_correct += float((bins_pred[sel] == predictor.q_to_bins(q_gt)[sel]).float().sum().item())
                        total_coord += int(sel.sum().item()) * d
                        pred_q = predictor.argmax_q(logits).to(torch.float32)
                        if t < k_transmit:
                            next_q = q_gt
                        elif tf_prob >= 1.0:
                            next_q = q_gt
                        elif tf_prob <= 0.0:
                            next_q = pred_q
                        else:
                            use_gt = (torch.rand(q_gt.shape, device=args.device) < tf_prob)
                            next_q = torch.where(use_gt, q_gt, pred_q)
                        cur_q = torch.where(sel.unsqueeze(-1), next_q, cur_q)
                        revealed = revealed | sel
                    loss_t.backward()
                    steps_left -= 1
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt2.step(); sched2.step()
                lv = total_bits / float(max(1, total_count))
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.stage2_steps or step in milestones2:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    acc = total_correct / float(max(1, total_coord))
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s2 step {step}/{args.stage2_steps} bits/tok={lv:.2f} avg={recent:.2f} "
                        f"acc={acc:.3f} K={k_transmit}/{n_steps} tf={tf_prob:.2f} "
                        f"lr={opt2.param_groups[0]['lr']:.2e} gd={gn:.2f} mem={mem:.2f}G "
                        f"elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="s2_step", step=step, bits_per_token=lv, bits_avg=recent,
                            acc=acc, k_transmit=k_transmit, n_steps=n_steps, tf_prob=tf_prob,
                            lr=opt2.param_groups[0]["lr"], grad=gn, mem_gb=mem,
                            elapsed_s=time.time() - t0)
                if step in milestones2:
                    ck = out_root / "ar" / f"pred_scalar_{args.tag}_s2_step{step}.pt"
                    torch.save(dict(step=step,
                                    predictor_state_dict={k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                                    args=vars(args), qada_ckpt=args.qada_ckpt,
                                    artifact=args.artifact, tables=args.tables,
                                    delta=args.delta), ck)
                    log(f"s2 milestone ckpt saved {ck}")
                    if args.eval_at_milestones and val_items and args.eval_set_steps > 0:
                        rows = eval_set_scalar(args, model, metric, decoder, predictor,
                                               val_items, q_val, val_indices, rec,
                                               f"s2step{step}_set", args.eval_set_steps,
                                               args.eval_set_k, max_items=args.eval_set_items)
                        all_set_rows.extend(rows)
                        predictor.train()

        sp = out_root / "results" / f"ar_scalar_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=all_eval_rows, set_rows=all_set_rows),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("SCALAR AR TRAIN DONE")


if __name__ == "__main__":
    main()
