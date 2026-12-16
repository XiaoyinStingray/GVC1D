#!/usr/bin/env python3
"""Stage 0b: learned codebook + adapter + decoder joint optimization (VQ-VAE style).

- Codebook in decoder token space, initialized from k-means on adapter(enc)
  tokens (K default 4096), then codebook + adapter + decoder are all trainable.
- Progressive set-by-set mask replacement during training: each sample picks a
  step t in 0..N sets; first t sets are replaced by quantized codebook tokens,
  remaining slots keep the learned mask token (mask prior preserved).
- Loss = LPIPS + DISTS + codebook loss + commitment loss.
- Saves adapted decoder/adapter ckpt and learned codebook for Stage 1/2.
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
    DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, decode_with_mask_transform, make_selection,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, build_items_from_files, cast_item_for_decoder,
)
from mask_replace.ar_model import (
    load_codebook, quantize_tokens, fit_kmeans, VQEncoderProj, VQDecoderProj,
)
from mask_replace.ar_train import build_adapter_codebooks


def vq_assign_indices(x, codebook, chunk_tokens=256):
    """Nearest Euclidean codebook index for x [N,L,D] -> [N,L] long."""
    d = x.shape[-1]
    flat = x.reshape(-1, d).float()
    cb = codebook.detach().float()
    cb_norm = (cb * cb).sum(dim=1)
    idx = torch.empty(flat.shape[0], dtype=torch.long, device=flat.device)
    with torch.no_grad():
        for s in range(0, flat.shape[0], chunk_tokens):
            xb = flat[s:s + chunk_tokens]
            xb_norm = (xb * xb).sum(dim=1, keepdim=True)
            dist = xb_norm + cb_norm.unsqueeze(0) - 2.0 * (xb @ cb.T)
            idx[s:s + chunk_tokens] = dist.argmin(dim=1)
    return idx.reshape(x.shape[:-1])


def sample_progressive_mask(args, n_slots, step):
    """Sample progressive set-by-set replacement mask (bool revealed [1,L])."""
    n_sets = max(1, args.vq_set_steps)
    r = random.random()
    p0 = args.vq_p0_prob
    p1 = args.vq_p1_prob
    if r < p0:
        t = 0
    elif r < p0 + p1:
        t = n_sets
    else:
        t = random.randint(1, n_sets - 1) if n_sets >= 2 else n_sets
    k = int(round(float(t) * n_slots / float(n_sets)))
    k = max(0, min(n_slots, k))
    g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + step)
    sel = torch.zeros(n_slots, dtype=torch.bool)
    if k > 0:
        sel[torch.randperm(n_slots, generator=g)[:k]] = True
    return sel.unsqueeze(0), t, k


def eval_vq(args, model, metric, decoder, adapter, proj_enc, proj_dec, codebook,
            val_items, rec, probe_name, p_values, max_items=64):
    if not val_items:
        return []
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = val_items[:max_items]
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            enc = item["enc_tokens"].to(device=device, dtype=torch.float32)
            x_tok = adapter(enc)  # [N,256,1024]
            z_tok = proj_enc(x_tok)  # [N,256,d]
            labels = quantize_tokens(z_tok, codebook)  # [N,256]
            q = proj_dec(codebook.to(device=device, dtype=torch.float32)[labels])
            tok_mse = float(((x_tok - q) ** 2).mean().item())
            xt_flat = x_tok.reshape(-1, x_tok.shape[-1])
            tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
            z_flat = z_tok.reshape(-1, z_tok.shape[-1])
            z_mse = float(((z_tok - codebook[labels]) ** 2).mean().item())
            z_var = float(z_flat.var(dim=0).mean().item()) + 1e-12
            repl = (q + pos.unsqueeze(0)).to(dtype=dec_dtype)
            base = item.get("baseline_metrics", None)
            for pval in p_values:
                if pval <= 0.0:
                    pred, _ = decoder(
                        item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
                        long_term_feature=item_dec.get("long_term_feature", None),
                        stack_shape=item_dec["stack_shape"],
                    )
                else:
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(device)

                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1),
                                           repl.to(dtype=mask_in.dtype), mask_in)

                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                row = dict(probe=probe_name, variant="quantized", item=i, p=float(pval),
                           lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                           msssim=m["msssim"], tok_mse=tok_mse,
                           tok_rel=tok_mse / tok_var,
                           z_mse=z_mse, z_rel=z_mse / z_var)
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                               psnr_before=base["psnr"], msssim_before=base["msssim"])
                rec.add(**row)
                rows.append(row)
            # continuous adapter p=1 reference
            cont = (x_tok + pos.unsqueeze(0)).to(dtype=dec_dtype)

            def tf_cont(mask_in, cont=cont):
                return cont.to(dtype=mask_in.dtype)

            pred, _ = decode_with_mask_transform(model, item_dec, device, tf_cont)
            m = compute_metrics(metric, item["target"], pred)
            row = dict(probe=probe_name, variant="continuous_p1", item=i, p=1.0,
                       lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                       msssim=m["msssim"], tok_mse=0.0, tok_rel=0.0,
                       z_mse=0.0, z_rel=0.0)
            if base is not None:
                row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                           psnr_before=base["psnr"], msssim_before=base["msssim"])
            rec.add(**row)
            rows.append(row)
    for variant in ("quantized", "continuous_p1"):
        for pval in ([1.0] if variant == "continuous_p1"
                     else [float(v) for v in p_values]):
            sub = [r for r in rows if r["variant"] == variant and r["p"] == pval]
            if sub:
                log(f"{probe_name} {variant} p={pval:.4f} n={len(sub)} "
                    f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                    f"dists={np.mean([r['dists'] for r in sub]):.5f} "
                    f"tok_rel={np.mean([r.get('tok_rel', 0) for r in sub]):.4f} "
                    f"z_rel={np.mean([r.get('z_rel', 0) for r in sub]):.4f}")
    return rows


def aggregate_vq_rows(rows):
    out = []
    keys = sorted(set((r["probe"], r["variant"], r["item"], r["p"]) for r in rows))
    for probe, variant, item, pval in keys:
        sub = [r for r in rows if r["probe"] == probe and r["variant"] == variant
               and r["item"] == item and r["p"] == pval]
        out.append(dict(probe=probe, variant=variant, item=item, p=pval, n=len(sub),
                        lpips=float(np.mean([r["lpips"] for r in sub])),
                        dists=float(np.mean([r["dists"] for r in sub])),
                        psnr=float(np.mean([r["psnr"] for r in sub])),
                        msssim=float(np.mean([r["msssim"] for r in sub])),
                        tok_mse=float(np.mean([r.get("tok_mse", 0) for r in sub])),
                        tok_rel=float(np.mean([r.get("tok_rel", 0) for r in sub])),
                        z_mse=float(np.mean([r.get("z_mse", 0) for r in sub])),
                        z_rel=float(np.mean([r.get("z_rel", 0) for r in sub]))))
    return out


def sample_adapter_tokens(args, train_items, adapter, device):
    rng = random.Random(args.seed)
    n_pick = min(len(train_items), args.codebook_train_items)
    sampled = rng.sample(train_items, n_pick)
    chunks = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(sampled), 64):
            batch = sampled[s:s + 64]
            enc = torch.cat([it["enc_tokens"].to(device=device, dtype=torch.float32)
                             for it in batch], dim=0)
            toks = adapter(enc)  # [B,256,1024]
            chunks.append(toks.reshape(-1, toks.shape[-1]).to(
                dtype=torch.float16, device="cpu"))
            if s == 0 or (s // 64 + 1) % 8 == 0:
                log(f"low-dim target extract: {min(s+64, len(sampled))}/{len(sampled)} "
                    f"elapsed={time.time()-t0:.1f}s")
    X_cpu = torch.cat(chunks, dim=0)
    del chunks
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if X_cpu.shape[0] > args.codebook_max_tokens:
        sel = torch.randperm(X_cpu.shape[0], generator=g)[:args.codebook_max_tokens]
        X_cpu = X_cpu[sel]
    return X_cpu.float().to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="vq_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--init_codebook", default="")
    p.add_argument("--build_init_codebook", type=int, default=1)
    p.add_argument("--rebuild_codebook", type=int, default=0)
    p.add_argument("--codebook_train_items", type=int, default=1024)
    p.add_argument("--codebook_max_tokens", type=int, default=262144)
    p.add_argument("--codebook_kmeans_iters", type=int, default=25)
    p.add_argument("--codebook_prefix", default="vq_init_k")
    p.add_argument("--codebook_size", type=int, default=4096)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--vq_dim", type=int, default=256)
    p.add_argument("--proj_hidden", type=int, default=1024)
    p.add_argument("--lr_decoder", type=float, default=1e-5)
    p.add_argument("--lr_adapter", type=float, default=5e-5)
    p.add_argument("--lr_proj", type=float, default=5e-5)
    p.add_argument("--freeze_adapter", type=int, default=1)
    p.add_argument("--codebook_batch_items", type=int, default=16)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--vq_codebook_weight", type=float, default=0.0)
    p.add_argument("--vq_commit_weight", type=float, default=0.25)
    p.add_argument("--ema_decay", type=float, default=0.9)
    p.add_argument("--dead_revive_interval", type=int, default=500)
    p.add_argument("--dead_window_steps", type=int, default=2000)
    p.add_argument("--dead_max_revive", type=int, default=64)
    p.add_argument("--vq_set_steps", type=int, default=8)
    p.add_argument("--vq_p0_prob", type=float, default=0.15)
    p.add_argument("--vq_p1_prob", type=float, default=0.25)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--val_eval_items", type=int, default=64)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    log(f"args: {vars(args)}")
    if args.vq_p0_prob + args.vq_p1_prob > 1.0:
        raise ValueError("vq_p0_prob + vq_p1_prob must <= 1")

    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    (out_root / "ar").mkdir(parents=True, exist_ok=True)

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

    rec = Recorder(out_root, "ar_vq", args.tag)
    all_eval_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = build_items_from_files(args, train_files, model, dlf, metric,
                                             args.device, "train", rec)
        val_items = (build_items_from_files(args, val_files, model, dlf, metric,
                                            args.device, "val", rec) if val_files else [])
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

        decoder = model.decoder
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        decoder.float()
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
        adapter = MaskAdapter(
            in_dim=768, out_dim=decoder.width,
            hidden=int(ca.get("adapter_hidden", 2048)),
            grid=decoder.grid_size,
            use_conv=bool(ca.get("adapter_conv", 1)),
        ).to(args.device).float()
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        log(f"loaded decoder+adapter from {args.init_ckpt} "
            f"(step={ckpt.get('step', '?')})")
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        # Low-dim VQ bottleneck init: PCA projection 1024->d + k-means codebook in d
        width = decoder.width
        vq_dim = min(int(args.vq_dim), width)
        X = sample_adapter_tokens(args, train_items, adapter, args.device)
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        if vq_dim < width:
            cov = (Xc.T @ Xc) / float(X.shape[0])
            evals, evecs = torch.linalg.eigh(cov)
            order = torch.argsort(evals, descending=True)
            evals = evals[order]
            V = evecs[:, order[:vq_dim]].contiguous()  # [width, d]
            explained = float(evals[:vq_dim].sum().item() /
                              evals.clamp_min(0).sum().item())
        else:
            V = torch.eye(width, device=args.device, dtype=torch.float32)
            explained = 1.0
        enc_w = V.T.contiguous()  # [d, width]
        enc_b = -(V.T @ mu.squeeze(0))
        dec_w = V.contiguous()  # [width, d]
        dec_b = mu.squeeze(0).clone()
        proj_enc = VQEncoderProj(width, vq_dim, args.proj_hidden).to(args.device).float()
        proj_dec = VQDecoderProj(vq_dim, width, args.proj_hidden).to(args.device).float()
        with torch.no_grad():
            proj_enc.base.weight.copy_(enc_w)
            proj_enc.base.bias.copy_(enc_b)
            proj_dec.base.weight.copy_(dec_w)
            proj_dec.base.bias.copy_(dec_b)
        # Learned PCA-initialized residual MLP projections; adapter frozen by default
        # so the target token manifold is stable while nonlinear P/Q learn a
        # codebook-friendly bottleneck (standard VQ-VAE encoder-projection setup).
        proj_enc.requires_grad_(True)
        proj_dec.requires_grad_(True)
        with torch.no_grad():
            Z = proj_enc(X)
            codebook_init, cb_meta = fit_kmeans(
                Z, k=args.codebook_size, iters=args.codebook_kmeans_iters,
                seed=args.seed, device=args.device, log_fn=log)
        log(f"low-dim VQ bottleneck: width={width} -> d={vq_dim}, PCA explained={explained:.4f}, "
            f"codebook K={codebook_init.shape[0]} recon_rel={cb_meta['recon_rel']:.4f}")
        del X, Xc, Z
        torch.cuda.empty_cache()
        codebook = nn.Parameter(
            codebook_init.to(args.device).float().clone(), requires_grad=False)
        ema_last_used = torch.zeros(codebook.shape[0], dtype=torch.long,
                                    device=args.device)
        total_revived = 0

        decoder.requires_grad_(True)
        if args.freeze_adapter:
            adapter.requires_grad_(False)
            log("adapter frozen; training decoder + P/Q + codebook(EMA)")
        else:
            adapter.requires_grad_(True)
            log("adapter unfrozen; training decoder + adapter + P/Q + codebook(EMA)")
        param_groups = [
            {"params": decoder.parameters(), "lr": args.lr_decoder},
            {"params": proj_enc.parameters(), "lr": args.lr_proj},
            {"params": proj_dec.parameters(), "lr": args.lr_proj},
        ]
        if not args.freeze_adapter:
            param_groups.append({"params": adapter.parameters(), "lr": args.lr_adapter})
        opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        milestones = sorted(set([max(1, args.steps // 4),
                                 max(1, args.steps // 2), args.steps]))
        log(f"vq train start steps={args.steps} milestones={milestones} "
            f"N_train={len(train_items)} N_val={len(val_items)} K={codebook.shape[0]} d={vq_dim} "
            f"set_steps={args.vq_set_steps} p0={args.vq_p0_prob} p1={args.vq_p1_prob} "
            f"ema_decay={args.ema_decay} dead_window={args.dead_window_steps} "
            f"dead_interval={args.dead_revive_interval} dead_max={args.dead_max_revive} "
            f"commit_w={args.vq_commit_weight} freeze_adapter={args.freeze_adapter} "
            f"cb_batch_items={args.codebook_batch_items} lr_proj={args.lr_proj}")

        def proj_meta():
            return dict(
                type="mlp_res", in_dim=int(width), vq_dim=int(vq_dim),
                hidden=int(args.proj_hidden),
                enc_state_dict={k: v.detach().cpu().float()
                                for k, v in proj_enc.state_dict().items()},
                dec_state_dict={k: v.detach().cpu().float()
                                for k, v in proj_dec.state_dict().items()},
            )

        def save_vq_ckpt(path, step):
            torch.save(dict(
                step=step,
                decoder_state_dict={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                adapter_state_dict={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                proj_enc_state_dict={k: v.detach().cpu() for k, v in proj_enc.state_dict().items()},
                proj_dec_state_dict={k: v.detach().cpu() for k, v in proj_dec.state_dict().items()},
                codebook_centroids=codebook.detach().cpu().float(),
                args=vars(args),
            ), path)

        def save_codebook_file(path, meta_extra=None):
            with torch.no_grad():
                proj_centroids = proj_dec(codebook).detach().cpu().float()  # [K,1024]
            meta = dict(k=int(codebook.shape[0]), vq_dim=int(vq_dim), dim=int(width),
                        target="adapter_proj_enc_learned", vq_tag=args.tag,
                        init_ckpt=args.init_ckpt)
            if meta_extra:
                meta.update(meta_extra)
            torch.save(dict(
                centroids=proj_centroids,
                raw_centroids=codebook.detach().cpu().float(),
                projection=proj_meta(),
                meta=meta,
            ), path)
            with open(path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

        loss_hist = []
        t0 = time.time()
        grid = decoder.grid_size
        n_slots = grid * grid
        cb_batch = max(1, int(args.codebook_batch_items))
        for step in range(1, args.steps + 1):
            n_pick = min(cb_batch, len(train_items))
            batch_items = random.sample(train_items, n_pick)
            encs_batch = torch.cat([
                bi["enc_tokens"].to(args.device, dtype=torch.float32)
                for bi in batch_items], dim=0)
            with torch.no_grad():
                x_all = adapter(encs_batch)  # [n_pick,256,1024]
                z_all = proj_enc(x_all)      # [n_pick,256,d] codebook stats
            choose = random.randrange(n_pick)
            it = batch_items[choose]
            if args.freeze_adapter:
                x_tok = x_all[choose:choose + 1]
            else:
                enc_single = it["enc_tokens"].to(args.device, dtype=torch.float32)
                x_tok = adapter(enc_single)
            z_e = proj_enc(x_tok)  # [1,256,d], grad -> P
            # VQ assignment + EMA codebook update + dead-code revival on richer batch
            with torch.no_grad():
                z_det = z_all.detach()
                idx_all = vq_assign_indices(z_det, codebook)
                k_size = codebook.shape[0]
                flat_idx = idx_all.reshape(-1)
                xf = z_det.reshape(-1, z_det.shape[-1])
                counts = torch.bincount(flat_idx, minlength=k_size).float()
                used = (counts > 0).nonzero(as_tuple=False).reshape(-1)
                if used.numel() > 0:
                    sums = torch.zeros_like(codebook.data)
                    sums.index_add_(0, flat_idx, xf)
                    means = sums[used] / counts[used].unsqueeze(1)
                    codebook.data[used] = (
                        args.ema_decay * codebook.data[used]
                        + (1.0 - args.ema_decay) * means)
                    ema_last_used[used] = step
                revived = 0
                n_dead_all = 0
                if (args.dead_revive_interval > 0 and
                        step % args.dead_revive_interval == 0):
                    dead = (step - ema_last_used) >= args.dead_window_steps
                    dead_idx = dead.nonzero(as_tuple=False).reshape(-1)
                    n_dead_all = int(dead_idx.numel())
                    if n_dead_all > 0 and args.dead_max_revive > 0:
                        order = torch.argsort(ema_last_used[dead_idx])
                        chosen_dead = dead_idx[order[:min(n_dead_all, args.dead_max_revive)]]
                        n_rev = int(chosen_dead.numel())
                        ridx = torch.randint(0, xf.shape[0], (n_rev,),
                                             device=xf.device)
                        codebook.data[chosen_dead] = xf[ridx].clone()
                        ema_last_used[chosen_dead] = step
                        revived = n_rev
                        total_revived += n_rev
                idx_cur = vq_assign_indices(z_e.detach(), codebook)
                q_z = codebook[idx_cur]
                # per-step utilization stats from richer codebook batch
                c_nz = counts[counts > 0]
                probs = c_nz / c_nz.sum().clamp_min(1.0)
                active = int(c_nz.numel())
                ppl = float(torch.exp(-(probs * probs.log()).sum()).item())
                n_stat_tokens = int(xf.shape[0])
            # straight-through in low-d VQ space; decoder sees Q(q_z) exactly
            q_z_st = z_e + (q_z - z_e).detach()
            q_dec = proj_dec(q_z_st)  # [N,256,1024]
            codebook_mse = ((q_z - z_e.detach()) ** 2).mean()
            commit_mse = ((z_e - q_z.detach()) ** 2).mean()
            tok_mse = float(((x_tok.detach() - q_dec.detach()) ** 2).mean().item())
            xt_flat = x_tok.detach().reshape(-1, x_tok.shape[-1])
            tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
            zt_flat = z_e.detach().reshape(-1, z_e.shape[-1])
            z_var = float(zt_flat.var(dim=0).mean().item()) + 1e-12
            codebook_rel = float(codebook_mse.detach()) / z_var
            commit_loss = commit_mse / z_var

            sel_cpu, t_set, k_rep = sample_progressive_mask(args, n_slots, step)
            sel = sel_cpu.to(args.device).unsqueeze(-1)
            pos_live = decoder.positional_embedding[1:1 + n_slots]
            repl = (q_dec + pos_live.unsqueeze(0)).to(dtype=torch.float32)

            z = it["z"].to(args.device).float()
            cond = {k: (v.to(args.device).float() if torch.is_tensor(v) else v)
                    for k, v in it["cond"].items()}
            ltf = it["long_term_feature"]
            ltf = ltf.to(args.device).float() if torch.is_tensor(ltf) else None

            def pre_hook(mod, xargs, sel=sel, repl=repl):
                x = xargs[0]
                mask_in = x[:, 1:1 + n_slots]
                new_mask = torch.where(sel, repl.to(dtype=mask_in.dtype), mask_in)
                return (torch.cat([x[:, :1], new_mask, x[:, 1 + n_slots:]], dim=1),)

            handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
            try:
                pred, _ = decoder(z, cond, fa_idx=it["fa_idx"],
                                  long_term_feature=ltf, stack_shape=it["stack_shape"])
            finally:
                handle.remove()
            rec_loss = opt_loss(metric, it["target"], pred, args.loss)
            loss = rec_loss + args.vq_commit_weight * commit_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()

            def _gn(params):
                tot = 0.0
                for qq in params:
                    if qq.grad is not None:
                        tot += float(qq.grad.detach().float().pow(2).sum().item())
                return math.sqrt(tot)

            gn_d = _gn(decoder.parameters())
            gn_a = _gn(adapter.parameters()) if not args.freeze_adapter else 0.0
            gn_p = _gn(list(proj_enc.parameters()) + list(proj_dec.parameters()))
            clip_params = (list(decoder.parameters()) +
                           list(proj_enc.parameters()) +
                           list(proj_dec.parameters()))
            if not args.freeze_adapter:
                clip_params += list(adapter.parameters())
            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            opt.step()
            sched.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                log(f"vq step {step}/{args.steps} loss={lv:.4f} "
                    f"avg{min(args.log_every, step)}={recent:.4f} "
                    f"rec={float(rec_loss.detach()):.4f} zmse={codebook_rel:.4f} "
                    f"cm={float(commit_loss.detach()):.4f} tok_rel={tok_mse/tok_var:.4f} "
                    f"act={active}/{codebook.shape[0]} ppl={ppl:.0f} "
                    f"rev={revived}/{n_dead_all} tokens={n_stat_tokens} "
                    f"set={t_set}/{args.vq_set_steps} frac={k_rep/n_slots:.3f} "
                    f"lr_d={opt.param_groups[0]['lr']:.2e} "
                    f"gd={gn_d:.2f} gp={gn_p:.2f} ga={gn_a:.3f} mem={mem:.2f}G "
                    f"elapsed={time.time()-t0:.1f}s")
                rec.add(probe="vq_train_step", step=step, loss=lv, loss_avg=recent,
                        rec_loss=float(rec_loss.detach()),
                        codebook_mse=float(codebook_mse.detach()),
                        codebook_rel=codebook_rel,
                        commit_loss=float(commit_loss.detach()),
                        tok_rel=tok_mse / tok_var,
                        active_codes=active, perplexity=ppl, revived=revived,
                        dead_total=n_dead_all, stat_tokens=n_stat_tokens,
                        total_revived=total_revived,
                        set_step=int(t_set), replaced_frac=k_rep / n_slots,
                        lr_decoder=opt.param_groups[0]["lr"],
                        grad_decoder=gn_d, grad_adapter=gn_a, grad_proj=gn_p,
                        mem_gb=mem, elapsed_s=time.time() - t0)
            if step in milestones:
                ckpt_path = out_root / "ar" / f"vq_{args.tag}_step{step}.pt"
                save_vq_ckpt(ckpt_path, step)
                save_codebook_file(
                    out_root / "ar" /
                    f"codebook_vq_k{codebook.shape[0]}_d{vq_dim}_{args.tag}.pt")
                log(f"vq milestone ckpt saved {ckpt_path}")
                rec.add(probe="milestone_ckpt", step=step, path=str(ckpt_path))
                if args.eval_at_milestones and val_items:
                    rows = eval_vq(args, model, metric, decoder, adapter,
                                   proj_enc, proj_dec, codebook,
                                   val_items, rec, f"vq_val_step{step}",
                                   args.eval_p, max_items=args.val_eval_items)
                    all_eval_rows.extend(rows)
                    decoder.train()
                    adapter.train()

        sp = out_root / "results" / f"ar_vq_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=aggregate_vq_rows(all_eval_rows)),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("AR VQ TRAIN DONE")


if __name__ == "__main__":
    main()
