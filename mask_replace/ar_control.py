#!/usr/bin/env python3
"""Control-token encoder-decoder on ft2 (8 control tokens, set-by-set mask update).

Encoder (encoder-side only): image tokens + mask tokens + latent + cond -> 8
control tokens (8 learnable control queries cross-attending to the 800-token
context), quantized by a small VQ codebook (K=256 -> 8 bits/control).

Decoder (frozen ft2 decoder): control tokens iteratively update their corresponding
interleaved mask-slot sets (each set = 32 mask slots, slot idx % 8 == set) via a
lightweight ControlAdapter inserted at decoder.ln_pre input; then original ft2
decoder produces the image. Unselected/missing control sets are no-op.

Training: LPIPS + DISTS (through frozen decoder) + VQ loss. K/subset random:
p0=0.1 K=0, otherwise K~U(1..8), random subset of sets. Eval: K=0/1/2/4/8 controls.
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
    DEFAULT_CKPT, DEFAULT_OUT, log, Recorder, compute_metrics, opt_loss,
    decode_with_mask_transform,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import MaskAdapter, collect_files, cast_item_for_decoder
from mask_replace.ar_cache import load_or_build_items
from mask_replace.finetune_big import build_items_from_files
from mask_replace.ar_model import SelfAttentionBlock, CrossAttentionBlock


class ControlEncoder(nn.Module):
    def __init__(self, width=1024, n_control=8, heads=8, n_layers=4, mlp_ratio=2.0):
        super().__init__()
        self.width = width
        self.n_control = n_control
        self.type_emb = nn.Parameter(torch.randn(4, width) * 0.02)
        self.query_emb = nn.Parameter(torch.zeros(n_control, width))
        self.set_pos = nn.Parameter(torch.zeros(n_control, width))
        self.cross_layers = nn.ModuleList([
            CrossAttentionBlock(width, heads, mlp_ratio) for _ in range(n_layers)
        ])
        self.self_layers = nn.ModuleList([
            SelfAttentionBlock(width, heads, mlp_ratio) for _ in range(1)
        ])
        self.ln_out = nn.LayerNorm(width)

    def init_set_positions(self, slot_pos, set_ids):
        # mean positional embedding of each interleaved set
        with torch.no_grad():
            for t in range(self.n_control):
                idx = set_ids == t
                self.set_pos[t].copy_(slot_pos[idx].mean(dim=0))

    def forward(self, image_tokens, mask_tokens, latent, cond_x):
        B = image_tokens.shape[0]
        te = self.type_emb
        kv = torch.cat([
            image_tokens + te[0].view(1, 1, -1),
            mask_tokens + te[1].view(1, 1, -1),
            latent + te[2].view(1, 1, -1),
            cond_x + te[3].view(1, 1, -1),
        ], dim=1)
        q = self.query_emb.unsqueeze(0).expand(B, -1, -1) + self.set_pos.unsqueeze(0)
        for blk in self.cross_layers:
            q = blk(q, kv)
        for blk in self.self_layers:
            q = blk(q)
        return self.ln_out(q)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size=256, dim=1024):
        super().__init__()
        self.codebook = nn.Parameter(torch.randn(codebook_size, dim) * 0.02)
        self.codebook_size = codebook_size

    def forward(self, z, temp=0.1):
        # unit-sphere VQ with soft-assignment STE + usage entropy to avoid collapse
        z_n = F.normalize(z.float(), dim=-1)
        cb = F.normalize(self.codebook.float(), dim=-1)
        flat = z_n.reshape(-1, z.shape[-1])
        sim = flat @ cb.T
        labels = sim.argmax(dim=1)
        q_hard = cb[labels].reshape_as(z_n)
        p = F.softmax(sim / temp, dim=-1)
        q_soft = (p @ cb).reshape_as(z_n)
        commit = (z_n - q_hard.detach()).pow(2).sum(dim=-1).mean()
        codebook_loss = (z_n.detach() - q_hard).pow(2).sum(dim=-1).mean()
        # usage entropy over the batch (encourage code diversity)
        p_bar = p.mean(dim=0).clamp_min(1e-8)
        usage_entropy = -(p_bar * p_bar.log()).sum()
        usage_loss = -usage_entropy  # minimize negative entropy = maximize entropy
        z_q_st = q_hard + q_soft - q_soft.detach()
        return z_q_st, labels.reshape(z.shape[:-1]), commit, codebook_loss, z_n, usage_loss


class SetUpdateBlock(nn.Module):
    """Direct control broadcast + residual MLP update for one set of slots."""
    def __init__(self, width=1024, heads=8, mlp_ratio=2.0):
        super().__init__()
        self.c_proj = nn.Linear(width, width)
        self.skip = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, int(width * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(width * mlp_ratio), width),
        )
        # zero-init last layers: exact no-op at init, but skip gives immediate
        # non-zero gradient to control/encoder from step 1.
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, q, c):
        # q [B,32,W], c [B,1,W]
        h = q + self.c_proj(c)
        return q + self.skip(c).expand_as(q) + self.mlp(h)


class ControlAdapter(nn.Module):
    def __init__(self, width=1024, n_control=8, n_slots=256, heads=8, mlp_ratio=2.0):
        super().__init__()
        self.width = width
        self.n_control = n_control
        self.n_slots = n_slots
        self.set_size = n_slots // n_control
        self.update = SetUpdateBlock(width, heads, mlp_ratio)
        # interleaved sets: set t = slots t, t+n_control, ...
        perm = torch.cat([torch.arange(t, n_slots, n_control) for t in range(n_control)])
        inv_perm = torch.argsort(perm)
        self.register_buffer("perm", perm.long())
        self.register_buffer("inv_perm", inv_perm.long())

    def forward(self, mask_slots, controls, selected_sets):
        if not selected_sets:
            zero = sum(p.sum() for p in self.parameters()) * 0.0
            return mask_slots + zero
        ordered = mask_slots.index_select(1, self.perm.to(mask_slots.device))
        for t in selected_sets:
            t = int(t)
            start = t * self.set_size
            end = start + self.set_size
            slots_t = ordered[:, start:end, :]
            c_t = controls[:, t:t + 1, :]
            updated = self.update(slots_t, c_t)
            parts = []
            if start > 0:
                parts.append(ordered[:, :start, :])
            parts.append(updated)
            if end < self.n_slots:
                parts.append(ordered[:, end:, :])
            ordered = torch.cat(parts, dim=1)
        return ordered.index_select(1, self.inv_perm.to(mask_slots.device))


def build_context(decoder, adapter, item, pos, device, d_slots=256):
    enc = item["enc_tokens"].to(device=device, dtype=torch.float32)
    if enc.dim() == 2:
        enc = enc.unsqueeze(0)
    with torch.no_grad():
        image_tokens = adapter(enc).float() + pos.unsqueeze(0)  # [B,256,W]
        mask_tokens = (decoder.mask_token.detach().float().reshape(1, 1, -1)
                       + pos.unsqueeze(0)).expand(enc.shape[0], -1, -1)
        z = item["z"].to(device=device, dtype=torch.float32)
        n, c, h, w = z.shape
        x = z.reshape(n, c * h, w).permute(0, 2, 1)
        latent = decoder.decoder_embed(x) + decoder.latent_token_positional_embedding[:w].to(x.dtype)
        cond = {k: (v.to(device=device, dtype=torch.float32) if torch.is_tensor(v) else v)
                for k, v in item["cond"].items()}
        cond_x = decoder.apply_feature_adaptor(cond, item["fa_idx"], item["stack_shape"])
    return image_tokens.float(), mask_tokens.float(), latent.float(), cond_x.float()


def decode_with_controls(decoder, item_dec, control_adapter, controls, selected_sets,
                         n_slots=256):
    def pre_hook(mod, xargs):
        x = xargs[0]
        mask_in = x[:, 1:1 + n_slots]
        new_mask = control_adapter(mask_in, controls, selected_sets).to(dtype=mask_in.dtype)
        return (torch.cat([x[:, :1], new_mask, x[:, 1 + n_slots:]], dim=1),)
    handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
    try:
        pred, _ = decoder(
            item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
            long_term_feature=item_dec.get("long_term_feature", None),
            stack_shape=item_dec["stack_shape"],
        )
    finally:
        handle.remove()
    return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="ctrl_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--val_file_offset", type=int, default=-1)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--n_control", type=int, default=8)
    p.add_argument("--enc_layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--codebook_size", type=int, default=256)
    p.add_argument("--commit_weight", type=float, default=0.0125)
    p.add_argument("--cb_weight", type=float, default=0.05)
    p.add_argument("--usage_weight", type=float, default=0.05)
    p.add_argument("--no_vq", type=int, default=0)
    p.add_argument("--unfreeze_decoder", type=int, default=0)
    p.add_argument("--lr_decoder", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_cb", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--p_zero", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_k", nargs="+", type=int, default=[0, 1, 2, 4, 8])
    p.add_argument("--val_eval_items", type=int, default=64)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    p.add_argument("--use_cache", type=int, default=1)
    p.add_argument("--save_at_milestones", type=int, default=1)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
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
    for q in model.parameters():
        q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters():
        q.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "ar_control", args.tag)
    all_eval_rows = []
    try:
        # Build/load baseline trajectory caches with ORIGINAL GVC1D model first
        if args.val_file_offset >= 0:
            files = []
            for d in [args.train_part_dir] + list(args.train_extra_parts):
                files.extend(sorted(Path(d).glob("*.mp4")))
                log(f"files from {d}: {len(sorted(Path(d).glob('*.mp4')))}")
            train_files = files[:args.train_clips]
            off = args.val_file_offset
            val_files = files[off:off + args.val_clips]
            log(f"selected train={len(train_files)} val={len(val_files)} (offset={off}) total={len(files)}")
        else:
            train_files, val_files = collect_files(args)
        train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                          metric, rec, build_items_from_files)
        val_items = load_or_build_items(args, val_files, "val", model, dlf,
                                        metric, rec, build_items_from_files)
        log(f"items ready train={len(train_items)} val={len(val_items)}")
        dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

        # Load frozen ft2 decoder + adapter
        decoder = model.decoder
        decoder.float()
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
        adapter = MaskAdapter(
            in_dim=768, out_dim=decoder.width,
            hidden=int(ca.get("adapter_hidden", 2048)),
            grid=decoder.grid_size,
            use_conv=bool(ca.get("adapter_conv", 1)),
        ).to(args.device).float()
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        adapter.eval()
        for q in list(decoder.parameters()) + list(adapter.parameters()):
            q.requires_grad_(False)
        if args.unfreeze_decoder:
            for q in decoder.parameters():
                q.requires_grad_(True)
            decoder.train()
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False
        log(f"loaded frozen ft2 decoder+adapter from {args.init_ckpt}")

        n_slots = decoder.grid_size ** 2
        pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
        # interleaved sets: slot idx % n_control
        slot_set_ids = torch.arange(n_slots, device=args.device) % args.n_control
        enc = ControlEncoder(width=decoder.width, n_control=args.n_control,
                             heads=args.heads, n_layers=args.enc_layers,
                             mlp_ratio=args.mlp_ratio).to(args.device).float()
        enc.init_set_positions(pos, slot_set_ids)
        vq = VectorQuantizer(codebook_size=args.codebook_size, dim=decoder.width).to(args.device).float()
        ctrl_adapter = ControlAdapter(width=decoder.width, n_control=args.n_control,
                                      n_slots=n_slots, heads=args.heads,
                                      mlp_ratio=args.mlp_ratio).to(args.device).float()
        log(f"control model params: encoder={sum(p.numel() for p in enc.parameters())/1e6:.2f}M "
            f"adapter={sum(p.numel() for p in ctrl_adapter.parameters())/1e6:.2f}M "
            f"vq={vq.codebook.numel()/1e6:.2f}M n_control={args.n_control} "
            f"codebook={args.codebook_size}")

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

        params = [
            {"params": enc.parameters(), "lr": args.lr},
            {"params": ctrl_adapter.parameters(), "lr": args.lr},
            {"params": [vq.codebook], "lr": args.lr_cb},
        ]
        if args.unfreeze_decoder:
            params.append({"params": decoder.parameters(), "lr": args.lr_decoder})
        opt = torch.optim.AdamW(params, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        milestones = sorted(set([max(1, args.steps // 4), max(1, args.steps // 2), args.steps]))

        def encode_controls(item):
            image_tokens, mask_tokens, latent, cond_x = build_context(decoder, adapter, item, pos, args.device)
            c_e = enc(image_tokens, mask_tokens, latent, cond_x)
            if args.no_vq:
                c_norm = F.normalize(c_e.float(), dim=-1)
                labels = torch.zeros(c_norm.shape[:-1], dtype=torch.long, device=c_norm.device)
                zero = torch.zeros((), device=c_norm.device)
                return c_norm, labels, zero, zero, c_norm, zero
            c_st, labels, commit, cb_loss, c_norm, usage_loss = vq(c_e)
            return c_st, labels, commit, cb_loss, c_norm, usage_loss

        @torch.no_grad()
        def eval_controls(probe_name, max_items):
            enc.eval(); ctrl_adapter.eval()
            t_eval0 = time.time()
            items = val_items[:min(max_items, len(val_items))]
            rows = []
            for i, item in enumerate(items):
                item_dec = cast_item_for_decoder(item, torch.float32, args.device)
                c_st, labels, _, _, c_norm, _ = encode_controls(item)
                base = item.get("baseline_metrics", {}) or {}
                base_bpp = float(item.get("baseline_bpp", 0.0))
                if args.no_vq:
                    variants = [("cont", c_st, k) for k in args.eval_k]
                else:
                    variants = [("cont", c_norm, args.n_control)] + [
                        ("vq", c_st, k) for k in args.eval_k
                    ]
                for variant, controls, kval in variants:
                    selected = list(range(kval))
                    pred = decode_with_controls(decoder, item_dec, ctrl_adapter,
                                                controls, selected, n_slots=n_slots)
                    m = compute_metrics(metric, item["target"], pred)
                    bits = (kval * math.log2(args.codebook_size) + 3.0) if variant == "vq" else 0.0
                    extra_bpp = bits / 65536.0
                    row = dict(probe=probe_name, item=i, variant=variant, K=kval,
                               bits=bits, extra_bpp=extra_bpp,
                               total_bpp=base_bpp + extra_bpp,
                               lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                               msssim=m["msssim"],
                               baseline_lpips=float(base.get("lpips", -1)),
                               baseline_dists=float(base.get("dists", -1)),
                               baseline_bpp=base_bpp)
                    rec.add(**row); rows.append(row)
                if i == 0 or (i + 1) % 16 == 0:
                    log(f"{probe_name} {i+1}/{len(items)} elapsed={time.time()-t_eval0:.1f}s")
            for variant in ("cont", "vq"):
                if args.no_vq and variant == "vq":
                    continue
                if args.no_vq and variant == "cont":
                    ks = args.eval_k
                else:
                    ks = [args.n_control] if variant == "cont" else args.eval_k
                for k in ks:
                    sub = [r for r in rows if r["variant"] == variant and r["K"] == k]
                    if not sub:
                        continue
                    log(f"{probe_name} {variant} K={k} n={len(sub)} "
                        f"bits={np.mean([r['bits'] for r in sub]):.1f} "
                        f"extra_bpp={np.mean([r['extra_bpp'] for r in sub]):.6f} "
                        f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                        f"dists={np.mean([r['dists'] for r in sub]):.5f}")
            return rows

        enc.train(); ctrl_adapter.train()
        loss_hist = []
        perc_hist = []
        vq_hist = []
        labels_window = []
        t0 = time.time()
        log(f"control train start steps={args.steps} milestones={milestones} "
            f"n_control={args.n_control} codebook={args.codebook_size}")
        for step in range(1, args.steps + 1):
            idx = random.randrange(len(train_items))
            it = train_items[idx]
            item_dec = cast_item_for_decoder(it, torch.float32, args.device)
            c_st, labels, commit, cb_loss, c_norm, usage_loss = encode_controls(it)
            # sample control subset
            if random.random() < args.p_zero:
                kval = 0
            else:
                kval = random.randint(1, args.n_control)
            perm = list(range(args.n_control))
            random.shuffle(perm)
            selected = sorted(perm[:kval])
            pred = decode_with_controls(decoder, item_dec, ctrl_adapter, c_st, selected, n_slots=n_slots)
            perc_loss = opt_loss(metric, it["target"], pred, "lpips_dists")
            loss = (perc_loss + args.cb_weight * cb_loss + args.commit_weight * commit
                    + args.usage_weight * usage_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(ctrl_adapter.parameters()) + [vq.codebook]
                + (list(decoder.parameters()) if args.unfreeze_decoder else []), 1.0).item())
            opt.step(); sched.step()
            lv = float(loss.detach().item())
            pv = float(perc_loss.detach().item())
            vv = float((args.cb_weight * cb_loss + args.commit_weight * commit
                        + args.usage_weight * usage_loss).detach().item())
            loss_hist.append(lv); perc_hist.append(pv); vq_hist.append(vv)
            labels_window.append(labels.detach().reshape(-1).cpu())
            if len(labels_window) > max(args.log_every, 1):
                labels_window = labels_window[-args.log_every:]
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                recent_p = sum(perc_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                recent_v = sum(vq_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                if args.no_vq:
                    active, ppl = 0, 0.0
                else:
                    all_lab = torch.cat(labels_window[-args.log_every:], dim=0)
                    counts = torch.bincount(all_lab, minlength=args.codebook_size)
                    active = int((counts > 0).sum().item())
                    pnz = counts[counts > 0].float()
                    ppl = float(torch.exp(-(pnz / pnz.sum() * (pnz / pnz.sum()).log()).sum()).item()) if active > 0 else 0.0
                mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                log(f"ctrl step {step}/{args.steps} loss={lv:.4f} avg={recent:.4f} "
                    f"perc={pv:.4f} avg_p={recent_p:.4f} vq={vv:.4f} avg_v={recent_v:.4f} "
                    f"K={kval}/{args.n_control} active={active}/{args.codebook_size} ppl={ppl:.0f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} gd={gn:.2f} mem={mem:.2f}G "
                    f"elapsed={time.time()-t0:.1f}s")
                rec.add(probe="ctrl_step", step=step, loss=lv, loss_avg=recent,
                        perc=recent_p, vq=recent_v, kval=kval, active=active, ppl=ppl,
                        lr=opt.param_groups[0]["lr"], grad=gn, mem_gb=mem,
                        elapsed_s=time.time() - t0)
            if step in milestones:
                if args.save_at_milestones:
                    ck_path = out_root / "ar" / f"control_{args.tag}_step{step}.pt"
                    ck_dict = dict(
                        step=step,
                        encoder_state_dict={k: v.detach().cpu() for k, v in enc.state_dict().items()},
                        adapter_state_dict={k: v.detach().cpu() for k, v in ctrl_adapter.state_dict().items()},
                        vq_state_dict={k: v.detach().cpu() for k, v in vq.state_dict().items()},
                        args=vars(args), init_ckpt=args.init_ckpt,
                    )
                    if args.unfreeze_decoder:
                        ck_dict["decoder_state_dict"] = {k: v.detach().cpu() for k, v in decoder.state_dict().items()}
                    torch.save(ck_dict, ck_path)
                    log(f"control ckpt saved {ck_path}")
                if args.eval_at_milestones and val_items:
                    enc.eval(); ctrl_adapter.eval()
                    rows = eval_controls(f"ctrlstep{step}_eval", args.val_eval_items)
                    all_eval_rows.extend(rows)
                    enc.train(); ctrl_adapter.train()
        sp = out_root / "results" / f"ar_control_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=all_eval_rows), f,
                      indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("CONTROL TRAIN DONE")


if __name__ == "__main__":
    main()
