#!/usr/bin/env python3
"""Two-stage importance-scored mask replacement fine-tune from ft2 step50000.

Stage 1: freeze decoder + adapter; train a query-based importance network on
         concat(cond_x[256], latent_tokens[32]) from decoder.ln_pre input.
         Differentiable top-p selection (STE) + noise on unselected mask slots
         whose magnitude is inversely proportional to importance, warmed up.
Stage 2: unfreeze decoder, adapter and importance network; no noise; sample p,
         replace top-p importance mask slots with adaptor image tokens.
Eval: fixed baseline contexts; compare importance top-p vs random vs bottom at
      the same replacement fraction p on val milestones and HEVC-B test.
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
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test

from mask_replace.run import (
    DATASETS, DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, make_selection,
)
from mask_replace.finetune import load_dlf, build_test_cache
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, build_items_from_files, make_cache_from_items,
    cast_item_for_decoder,
)


class CrossAttentionBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio=2.0):
        super().__init__()
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, q, kv):
        qn = self.ln_q(q)
        kvn = self.ln_kv(kv)
        q = q + self.attn(qn, kvn, kvn, need_weights=False)[0]
        q = q + self.mlp(self.ln_mlp(q))
        return q


class MaskImportanceNet(nn.Module):
    """Per-slot importance logits from concat(cond_x[256], latent[32]) tokens.

    Inputs:
        cond_x : [N, 256, width] decoder conditional feature tokens
        latent : [N, 32, width]  decoder-embedded latent tokens (+ pos emb)
    Output:
        scores : [N, 256] importance logits (higher = more important)
    """

    def __init__(self, width=1024, grid=16, num_layers=2, num_heads=8,
                 mlp_ratio=2.0):
        super().__init__()
        n_slots = grid * grid
        self.queries = nn.Parameter(torch.randn(n_slots, width) * 0.02)
        self.type_emb = nn.Parameter(torch.zeros(2, width))
        self.layers = nn.ModuleList([
            CrossAttentionBlock(width, num_heads, mlp_ratio)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def init_queries_from_decoder(self, pos_queries):
        with torch.no_grad():
            self.queries.copy_(pos_queries.float())

    def forward(self, cond_x, latent_tokens):
        n = cond_x.shape[0]
        kv = torch.cat([
            cond_x + self.type_emb[0].to(dtype=cond_x.dtype),
            latent_tokens + self.type_emb[1].to(dtype=latent_tokens.dtype),
        ], dim=1)
        q = self.queries.to(dtype=kv.dtype).unsqueeze(0).expand(n, -1, -1)
        for layer in self.layers:
            q = layer(q, kv)
        return self.head(self.norm(q)).squeeze(-1)


def normalize_scores(scores):
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
    return (scores - mean) / std


def top_p_mask(scores, p, largest=True):
    """Hard top-p (or bottom-p when largest=False) boolean mask [N, L]."""
    n_slots = scores.shape[1]
    k = int(round(float(p) * n_slots))
    if k <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if k >= n_slots:
        return torch.ones_like(scores, dtype=torch.bool)
    idx = torch.topk(scores, k, dim=-1, largest=largest, sorted=False).indices
    sel = torch.zeros_like(scores, dtype=torch.bool)
    sel.scatter_(1, idx, True)
    return sel


def differentiable_top_p_gate(scores, p, ste_temp):
    """Hard top-p forward + soft sigmoid STE backward; returns (gate, bool sel)."""
    n_slots = scores.shape[1]
    k = int(round(float(p) * n_slots))
    sel = top_p_mask(scores, p, largest=True)
    if k <= 0:
        return torch.zeros_like(scores), sel
    if k >= n_slots:
        return torch.ones_like(scores), sel
    z = normalize_scores(scores)
    sorted_z, _ = torch.sort(z, dim=-1, descending=True)
    tau = sorted_z[:, k - 1:k].detach()
    soft = torch.sigmoid((z - tau) / max(float(ste_temp), 1e-4))
    gate = sel.float() + soft - soft.detach()
    return gate, sel


def inverse_importance_noise(scores, mask_in, sel, noise_mult):
    """Gaussian noise on unselected mask slots, larger for lower importance.

    sigma_i = noise_mult * base_std * (1 - minmax_norm(score_i)).detach()
    Only slots with sel=False receive noise.
    """
    if noise_mult <= 0.0:
        return torch.zeros_like(mask_in)
    s = scores.detach()
    smin = s.min(dim=-1, keepdim=True).values
    smax = s.max(dim=-1, keepdim=True).values
    r = (s - smin) / (smax - smin).clamp_min(1e-6)
    inv = (1.0 - r).clamp(0.0, 1.0)
    base_std = mask_in.detach().float().std(dim=-1, keepdim=True).clamp_min(1e-6)
    sigma = (noise_mult * inv.unsqueeze(-1) * base_std).to(dtype=mask_in.dtype)
    eps = torch.randn_like(mask_in, dtype=torch.float32).to(dtype=mask_in.dtype)
    keep = (~sel).unsqueeze(-1).to(dtype=mask_in.dtype)
    return eps * sigma * keep


def decoder_token_layout(decoder):
    grid = decoder.grid_size
    n_slots = grid * grid
    n_latent = decoder.num_latent_tokens
    mask_start = 1
    latent_start = 1 + n_slots
    cond_start = 1 + n_slots + n_latent
    return grid, n_slots, n_latent, mask_start, latent_start, cond_start


def train_step(args, model, metric, item, adapter, scorer, p_frac, noise_mult):
    device = args.device
    decoder = model.decoder
    grid, n_slots, n_latent, mask_start, latent_start, cond_start = decoder_token_layout(decoder)
    enc = item["enc_tokens"].to(device)
    content_tok = adapter(enc)
    pos_live = decoder.positional_embedding[1:1 + n_slots]
    content = content_tok.to(dtype=pos_live.dtype) + pos_live.unsqueeze(0)
    z = item["z"].to(device).float()
    cond = {k: (v.to(device).float() if torch.is_tensor(v) else v)
            for k, v in item["cond"].items()}
    ltf = item["long_term_feature"]
    ltf = ltf.to(device).float() if torch.is_tensor(ltf) else None
    stats = {}

    def pre_hook(mod, xargs):
        x = xargs[0]
        mask_in = x[:, mask_start:mask_start + n_slots]
        latent = x[:, latent_start:latent_start + n_latent]
        cond_in = x[:, cond_start:cond_start + n_slots]
        scores = scorer(cond_in.float(), latent.float())
        gate, sel = differentiable_top_p_gate(scores, p_frac, args.ste_temp)
        repl = content.to(dtype=mask_in.dtype)
        g = gate.unsqueeze(-1)
        new_mask = g * repl + (1.0 - g) * mask_in
        if noise_mult > 0.0:
            new_mask = new_mask + inverse_importance_noise(scores, mask_in, sel, noise_mult)
        stats["score_std"] = float(scores.detach().std(unbiased=False).item())
        stats["sel_frac"] = float(sel.float().mean().item())
        new_x = torch.cat([
            x[:, :mask_start], new_mask, x[:, mask_start + n_slots:],
        ], dim=1)
        return (new_x,)

    handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
    try:
        pred, _ = decoder(
            z, cond, fa_idx=item["fa_idx"],
            long_term_feature=ltf, stack_shape=item["stack_shape"],
        )
    finally:
        handle.remove()
    loss = opt_loss(metric, item["target"], pred, args.loss)
    return loss, stats


def decode_with_selection(args, model, item_dec, content, scorer, p, select_mode, seed):
    """Eval-only decode with hard selection policy (no noise, no STE)."""
    device = args.device
    decoder = model.decoder
    grid, n_slots, n_latent, mask_start, latent_start, cond_start = decoder_token_layout(decoder)
    z = item_dec["z"]
    cond = item_dec["cond"]
    ltf = item_dec.get("long_term_feature", None)

    def pre_hook(mod, xargs):
        x = xargs[0]
        mask_in = x[:, mask_start:mask_start + n_slots]
        n = mask_in.shape[0]
        if select_mode == "random":
            sel = make_selection(n, grid, p, seed=seed).to(device)
        elif select_mode in ("score", "bottom"):
            latent = x[:, latent_start:latent_start + n_latent]
            cond_in = x[:, cond_start:cond_start + n_slots]
            scores = scorer(cond_in.float(), latent.float())
            sel = top_p_mask(scores, p, largest=(select_mode == "score"))
        else:
            raise ValueError(f"unknown select_mode={select_mode}")
        sel = sel.unsqueeze(-1)
        new_mask = torch.where(sel, content.to(dtype=mask_in.dtype), mask_in)
        new_x = torch.cat([
            x[:, :mask_start], new_mask, x[:, mask_start + n_slots:],
        ], dim=1)
        return (new_x,)

    handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
    try:
        pred, _ = decoder(
            z, cond, fa_idx=item_dec["fa_idx"],
            long_term_feature=ltf, stack_shape=item_dec["stack_shape"],
        )
    finally:
        handle.remove()
    return pred


def eval_cache_select(args, model, metric, cache, adapter, scorer, probe_name, rec,
                      p_values, select_mode="score", baseline_p0=False, max_items=0):
    device = args.device
    decoder = model.decoder
    grid, n_slots, *_ = decoder_token_layout(decoder)
    dtype = decoder.mask_token.dtype
    dec_dtype = next(decoder.parameters()).dtype
    items = sorted(cache.items(), key=lambda kv: kv[0])
    if max_items and max_items > 0:
        items = items[:max_items]
    content_by_key = {}
    with torch.no_grad():
        for key, item in items:
            enc = item["enc_tokens"].to(device).float()
            c = adapter(enc)
            pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
            content_by_key[key] = (c.float() + pos.unsqueeze(0))
    rows = []
    with torch.no_grad():
        for key, item in items:
            cname, qp, f = key
            base = item.get("baseline_metrics", None)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            for p in p_values:
                if p <= 0.0 and baseline_p0 and base is not None:
                    m = base
                elif p <= 0.0:
                    handle = None
                    pred, _ = decoder(
                        item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
                        long_term_feature=item_dec.get("long_term_feature", None),
                        stack_shape=item_dec["stack_shape"],
                    )
                    m = compute_metrics(metric, item["target"], pred)
                else:
                    pred = decode_with_selection(
                        args, model, item_dec, content_by_key[key], scorer,
                        p, select_mode, seed=args.seed + 1000 + f,
                    )
                    m = compute_metrics(metric, item["target"], pred)
                row = dict(probe=probe_name, select_mode=select_mode, clip=cname, qp=qp,
                           frame=f, p=float(p), lpips=m["lpips"], dists=m["dists"],
                           psnr=m["psnr"], msssim=m["msssim"],
                           bpp=item.get("baseline_bpp", None))
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                               psnr_before=base["psnr"], msssim_before=base["msssim"],
                               delta_lpips=m["lpips"] - base["lpips"],
                               delta_dists=m["dists"] - base["dists"])
                rec.add(**row)
                rows.append(row)
    log(f"{probe_name} [{select_mode}] done: {len(rows)} records")
    return rows


def eval_val_modes(args, model, metric, cache, adapter, scorer, tag_step, rec,
                   modes=("score", "random", "bottom")):
    if not cache:
        return []
    was_training = scorer.training
    scorer.eval()
    out = []
    for mode in modes:
        rows = eval_cache_select(
            args, model, metric, cache, adapter, scorer,
            f"val_{mode}_{tag_step}", rec, args.eval_p,
            select_mode=mode, baseline_p0=False, max_items=args.val_eval_items,
        )
        out.extend(rows)
    if was_training:
        scorer.train()
    return out


def aggregate_rows(rows):
    out = []
    keys = sorted(set((r["select_mode"], r["clip"], r["qp"], r["p"]) for r in rows))
    for mode, c, q, pp in keys:
        sub = [r for r in rows
               if r["select_mode"] == mode and r["clip"] == c and r["qp"] == q and r["p"] == pp]
        out.append(dict(select_mode=mode, clip=c, qp=q, p=pp, n=len(sub),
                        lpips=float(np.mean([r["lpips"] for r in sub])),
                        dists=float(np.mean([r["dists"] for r in sub])),
                        psnr=float(np.mean([r["psnr"] for r in sub])),
                        msssim=float(np.mean([r["msssim"] for r in sub]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="sel_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step50000.pt")
    p.add_argument("--scorer_ckpt", default="")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    # stages
    p.add_argument("--stage1_steps", type=int, default=30000)
    p.add_argument("--stage2_steps", type=int, default=100000)
    p.add_argument("--stage1_warmup", type=int, default=200)
    p.add_argument("--stage2_warmup", type=int, default=200)
    p.add_argument("--skip_stage1", type=int, default=0)
    # optimizer
    p.add_argument("--lr_scorer", type=float, default=2e-4)
    p.add_argument("--lr_adapter", type=float, default=2e-4)
    p.add_argument("--lr_decoder", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    # scorer
    p.add_argument("--scorer_layers", type=int, default=2)
    p.add_argument("--scorer_heads", type=int, default=8)
    p.add_argument("--scorer_mlp_ratio", type=float, default=2.0)
    # selection / noise
    p.add_argument("--ste_temp", type=float, default=0.1)
    p.add_argument("--noise_base_frac", type=float, default=0.5)
    p.add_argument("--noise_warmup_steps", type=int, default=5000)
    p.add_argument("--stage1_p_min", type=float, default=0.03)
    p.add_argument("--p_min", type=float, default=0.0)
    p.add_argument("--p_max", type=float, default=1.0)
    p.add_argument("--stage1_p_zero_prob", type=float, default=0.0)
    p.add_argument("--p_zero_prob", type=float, default=0.30)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--log_every", type=int, default=100)
    # eval
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--eval_dataset", default="HEVC_B")
    p.add_argument("--eval_clips", nargs="+", default=["0-4"])
    p.add_argument("--eval_frames", nargs="+", default=["1-4"])
    p.add_argument("--eval_qps", nargs="+", type=int, default=[0, 7])
    p.add_argument("--val_eval_items", type=int, default=128)
    p.add_argument("--milestone_bottom", type=int, default=1)
    p.add_argument("--skip_test_eval", type=int, default=0)
    args = p.parse_args()

    args.eval_clips = parse_int_list(args.eval_clips)
    args.eval_frames = parse_int_list(args.eval_frames)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    log(f"args: {vars(args)}")
    log(f"torch={torch.__version__} cuda={torch.version.cuda} device={args.device} "
        f"gpu={torch.cuda.get_device_name(args.gpu)}")

    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    (out_root / "finetune").mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for p_ in metric.parameters():
        p_.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "finetune_select", args.tag)
    test_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = build_items_from_files(args, train_files, model, dlf, metric,
                                             args.device, "train", rec)
        val_items = (build_items_from_files(args, val_files, model, dlf, metric,
                                            args.device, "val", rec) if val_files else [])
        val_cache = make_cache_from_items(val_items)
        test_cache = {}
        if not args.skip_test_eval:
            test_cache = build_test_cache(args, model, dlf, metric, args.device)
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

        # Load ft2 checkpoint (decoder + adapter) and keep decoder fp32 for training.
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        decoder = model.decoder
        decoder.float()
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        grid = decoder.grid_size
        adapter = MaskAdapter(
            in_dim=768, out_dim=decoder.width,
            hidden=int(ckpt_args.get("adapter_hidden", 2048)),
            grid=grid, use_conv=bool(ckpt_args.get("adapter_conv", 1)),
        ).to(args.device).float()
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        log(f"loaded init ckpt {args.init_ckpt} (step={ckpt.get('step', '?')})")

        scorer = MaskImportanceNet(
            width=decoder.width, grid=grid,
            num_layers=args.scorer_layers, num_heads=args.scorer_heads,
            mlp_ratio=args.scorer_mlp_ratio,
        ).to(args.device).float()
        with torch.no_grad():
            pos_q = (decoder.mask_token[0].float() +
                     decoder.positional_embedding[1:1 + grid * grid].float())
        scorer.init_queries_from_decoder(pos_q)
        if args.scorer_ckpt:
            sck = torch.load(args.scorer_ckpt, map_location="cpu")
            scorer.load_state_dict(sck["scorer_state_dict"], strict=True)
            log(f"loaded scorer ckpt {args.scorer_ckpt}")
        log(f"params: scorer={sum(p.numel() for p in scorer.parameters())/1e6:.2f}M "
            f"adapter={sum(p.numel() for p in adapter.parameters())/1e6:.2f}M "
            f"decoder={sum(p.numel() for p in decoder.parameters())/1e6:.2f}M")

        # fp32 eager attention for training + milestone eval
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        n_slots_total = grid * grid

        def sample_p(stage):
            if stage == 1:
                if random.random() < args.stage1_p_zero_prob:
                    return 0.0
                p_val = random.uniform(args.stage1_p_min, args.p_max)
                # stage1 has frozen decoder: keep 1 <= k <= L-1 so the STE
                # gate always carries a gradient to the scorer.
                k = max(1, min(n_slots_total - 1, int(round(p_val * n_slots_total))))
                return float(k) / float(n_slots_total)
            if random.random() < args.p_zero_prob:
                return 0.0
            return random.uniform(args.p_min, args.p_max)

        def make_scheduler(optimizer, total_steps, warmup_steps):
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # ---------------- Stage 1: train scorer only, decoder/adapter frozen ----------------
        if args.stage1_steps > 0 and not args.skip_stage1:
            decoder.requires_grad_(False)
            adapter.requires_grad_(False)
            scorer.requires_grad_(True)
            scorer.train()
            opt = torch.optim.AdamW([
                {"params": scorer.parameters(), "lr": args.lr_scorer},
            ], weight_decay=args.weight_decay)
            sched = make_scheduler(opt, args.stage1_steps, args.stage1_warmup)
            log(f"stage1 start steps={args.stage1_steps} noise_frac={args.noise_base_frac} "
                f"noise_warmup={args.noise_warmup_steps} ste_temp={args.ste_temp}")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.stage1_steps + 1):
                it = random.choice(train_items)
                p_frac = sample_p(1)
                if args.noise_base_frac > 0.0:
                    if args.noise_warmup_steps > 0:
                        noise_mult = args.noise_base_frac * min(
                            1.0, float(step) / float(args.noise_warmup_steps))
                    else:
                        noise_mult = args.noise_base_frac
                else:
                    noise_mult = 0.0
                loss, stats = train_step(args, model, metric, it, adapter, scorer,
                                         p_frac, noise_mult)
                if not loss.requires_grad:
                    log(f"WARN stage1 step {step}: loss has no grad p={p_frac:.4f}, skip")
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn_s = float(torch.nn.utils.clip_grad_norm_(list(scorer.parameters()), 1.0).item())
                opt.step()
                sched.step()
                lv = float(loss.detach().item())
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.stage1_steps:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    lr_s = opt.param_groups[0]["lr"]
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s1 step {step}/{args.stage1_steps} loss={lv:.5f} "
                        f"avg{min(args.log_every, step)}={recent:.5f} p={p_frac:.3f} "
                        f"noise={noise_mult:.4f} lr_s={lr_s:.2e} grad_s={gn_s:.3f} "
                        f"score_std={stats.get('score_std', 0):.4f} "
                        f"sel_frac={stats.get('sel_frac', 0):.3f} "
                        f"mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="stage1_step", step=step, loss=lv, loss_avg=recent,
                            p_frac=float(p_frac), noise_mult=float(noise_mult),
                            lr_scorer=float(lr_s), grad_scorer=gn_s,
                            mem_gb=mem, elapsed_s=time.time() - t0, **stats)
            s1_path = out_root / "finetune" / f"{args.tag}_stage1_step{args.stage1_steps}.pt"
            torch.save(dict(
                step=args.stage1_steps,
                scorer_state_dict={k: v.detach().cpu() for k, v in scorer.state_dict().items()},
                args=vars(args),
            ), s1_path)
            log(f"stage1 ckpt saved {s1_path}")
            rec.add(probe="stage1_ckpt", step=args.stage1_steps, path=str(s1_path))
            eval_val_modes(args, model, metric, val_cache, adapter, scorer,
                           f"s1step{args.stage1_steps}", rec, modes=("score", "random"))
            scorer.train()

        # ---------------- Stage 2: unfreeze decoder + adapter + scorer, no noise ----------------
        if args.stage2_steps > 0:
            decoder.requires_grad_(True)
            adapter.requires_grad_(True)
            scorer.requires_grad_(True)
            scorer.train()
            opt = torch.optim.AdamW([
                {"params": decoder.parameters(), "lr": args.lr_decoder},
                {"params": adapter.parameters(), "lr": args.lr_adapter},
                {"params": scorer.parameters(), "lr": args.lr_scorer},
            ], weight_decay=args.weight_decay)
            sched = make_scheduler(opt, args.stage2_steps, args.stage2_warmup)
            milestones = sorted(set([
                max(1, args.stage2_steps // 4),
                max(1, args.stage2_steps // 2),
                args.stage2_steps,
            ]))
            log(f"stage2 start steps={args.stage2_steps} milestones={milestones} "
                f"N_train={len(train_items)} N_val={len(val_items)}")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.stage2_steps + 1):
                it = random.choice(train_items)
                p_frac = sample_p(2)
                loss, stats = train_step(args, model, metric, it, adapter, scorer,
                                         p_frac, 0.0)
                if not loss.requires_grad:
                    log(f"WARN stage2 step {step}: loss has no grad p={p_frac:.4f}, skip")
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()

                def _grad_norm(params):
                    total = 0.0
                    for q in params:
                        if q.grad is not None:
                            total += float(q.grad.detach().float().pow(2).sum().item())
                    return math.sqrt(total)

                gn_d = _grad_norm(decoder.parameters())
                gn_a = _grad_norm(adapter.parameters())
                gn_s = _grad_norm(scorer.parameters())
                torch.nn.utils.clip_grad_norm_(
                    list(decoder.parameters()) + list(adapter.parameters()) +
                    list(scorer.parameters()), 1.0)
                opt.step()
                sched.step()
                lv = float(loss.detach().item())
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.stage2_steps or step in milestones:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    lr_d = opt.param_groups[0]["lr"]
                    lr_sc = opt.param_groups[2]["lr"]
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s2 step {step}/{args.stage2_steps} loss={lv:.5f} "
                        f"avg{min(args.log_every, step)}={recent:.5f} p={p_frac:.3f} "
                        f"lr_d={lr_d:.2e} lr_s={lr_sc:.2e} grad_d={gn_d:.3f} "
                        f"grad_a={gn_a:.3f} grad_s={gn_s:.3f} "
                        f"score_std={stats.get('score_std', 0):.4f} "
                        f"sel_frac={stats.get('sel_frac', 0):.3f} mem={mem:.2f}G "
                        f"elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="stage2_step", step=step, loss=lv, loss_avg=recent,
                            p_frac=float(p_frac), lr_decoder=float(lr_d),
                            lr_scorer=float(lr_sc), grad_decoder=gn_d,
                            grad_adapter=gn_a, grad_scorer=gn_s, mem_gb=mem,
                            elapsed_s=time.time() - t0, **stats)
                if step in milestones:
                    ckpt_path = out_root / "finetune" / f"{args.tag}_stage2_step{step}.pt"
                    torch.save(dict(
                        step=step,
                        decoder_state_dict={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                        adapter_state_dict={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                        scorer_state_dict={k: v.detach().cpu() for k, v in scorer.state_dict().items()},
                        args=vars(args),
                    ), ckpt_path)
                    log(f"milestone ckpt saved {ckpt_path}")
                    rec.add(probe="milestone_ckpt", stage=2, step=step, path=str(ckpt_path))
                    modes = ("score", "random", "bottom") if args.milestone_bottom else ("score", "random")
                    eval_val_modes(args, model, metric, val_cache, adapter, scorer,
                                   f"s2step{step}", rec, modes=modes)
                    scorer.train()

        # restore eval mode / flash attention / half decoder for final test eval
        ga_module._HAS_FLASH_ATTN = old_flash
        model.decoder.half()
        scorer.eval()
        adapter.eval()
        if not args.skip_test_eval:
            for mode in ("score", "random", "bottom"):
                rows = eval_cache_select(
                    args, model, metric, test_cache, adapter, scorer,
                    f"test_{mode}", rec, args.eval_p,
                    select_mode=mode, baseline_p0=False,
                )
                test_rows.extend(rows)
        sp = out_root / "results" / f"finetune_select_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), final=aggregate_rows(test_rows)),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
    finally:
        rec.close()
    log("FINETUNE_SELECT ALL DONE")


if __name__ == "__main__":
    main()
