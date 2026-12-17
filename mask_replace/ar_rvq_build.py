#!/usr/bin/env python3
"""Build offline PCA + residual-VQ codebooks from cached train adapter tokens.

No gradient training: uses frozen ft2 adapter, train cache, PCA + Lloyd kmeans.
Saves artifact consumed by ar_rvq_codec / eval scripts.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from mask_replace.run import DEFAULT_CKPT, DEFAULT_OUT, log
from mask_replace.finetune_big import MaskAdapter, collect_files
from mask_replace.ar_cache import load_or_build_items
from mask_replace.ar_model import fit_kmeans, quantize_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="v1")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--ft2_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--pca_items", type=int, default=2048)
    p.add_argument("--vq_dim", type=int, default=256)
    p.add_argument("--codebook_size", type=int, default=4096)
    p.add_argument("--stages", type=int, default=4)
    p.add_argument("--kmeans_iters", type=int, default=20)
    p.add_argument("--max_tokens", type=int, default=524288)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    (out_root / "ar").mkdir(parents=True, exist_ok=True)
    (out_root / "results").mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ft2_ckpt, map_location="cpu")
    ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=1024,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=16, use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
    adapter.eval()
    for q in adapter.parameters():
        q.requires_grad_(False)
    log(f"loaded frozen adapter from {args.ft2_ckpt}")

    train_files, val_files = collect_files(args)
    # cache_key does not depend on model/DLF; read cache directly via load_or_build with dummy args
    cache_dir = out_root / "ar" / "cache"
    from mask_replace.ar_cache import cache_key
    tpath = cache_dir / cache_key(args, train_files, "train")
    vpath = cache_dir / cache_key(args, val_files, "val")
    if not tpath.exists():
        raise FileNotFoundError(f"train cache missing: {tpath}")
    t0 = time.time()
    log(f"loading train cache: {tpath}")
    train_items = torch.load(tpath, map_location="cpu", weights_only=False)["items"]
    log(f"train cache loaded: {len(train_items)} items in {time.time()-t0:.1f}s")
    t0 = time.time()
    log(f"loading val cache: {vpath}")
    val_items = torch.load(vpath, map_location="cpu", weights_only=False)["items"]
    log(f"val cache loaded: {len(val_items)} items in {time.time()-t0:.1f}s")

    # ---- PCA on train adapter tokens (sample pca_items) ----
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    pca_idx = torch.randperm(len(train_items), generator=g)[:min(args.pca_items, len(train_items))].tolist()
    t0 = time.time()
    sum_x = torch.zeros(1024, dtype=torch.float64, device=args.device)
    sum_xx = torch.zeros(1024, 1024, dtype=torch.float64, device=args.device)
    ntok = 0
    with torch.no_grad():
        for bi in range(0, len(pca_idx), 32):
            batch = [train_items[i] for i in pca_idx[bi:bi + 32]]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc)
            xf = x.reshape(-1, 1024).float()
            # accumulate in float64 chunks on GPU memory may be large; use float32 sums via matmul then convert
            sum_x += xf.sum(dim=0).double()
            sum_xx += (xf.T @ xf).double()
            ntok += xf.shape[0]
            if bi == 0 or (bi // 32 + 1) % 16 == 0:
                log(f"PCA pass {min(bi+32, len(pca_idx))}/{len(pca_idx)} items tokens={ntok} elapsed={time.time()-t0:.1f}s")
    mu = (sum_x / ntok).float()
    cov = (sum_xx / ntok - mu.double().unsqueeze(1) @ mu.double().unsqueeze(0)).float()
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(1e-12)
    evecs = evecs[:, order]
    tot = float(evals.sum().item())
    for d in [16, 32, 64, 128, 256, 512]:
        log(f"train PCA explained d={d}: {float(evals[:d].sum().item()/tot):.4f}")
    d = min(args.vq_dim, 1024)
    V = evecs[:, :d].contiguous()  # [1024,d]
    t0 = time.time()
    log(f"PCA done tokens={ntok} d={d} explained={float(evals[:d].sum().item()/tot):.4f} elapsed={time.time()-t0:.1f}s")
    del sum_x, sum_xx, cov, evecs
    torch.cuda.empty_cache()

    # ---- collect train PCA tokens for kmeans ----
    t0 = time.time()
    chunks = []
    total = 0
    with torch.no_grad():
        # deterministic random subset of items to fill max_tokens
        order_items = torch.randperm(len(train_items), generator=torch.Generator().manual_seed(args.seed + 1)).tolist()
        for bi in range(0, len(order_items), 64):
            if total >= args.max_tokens:
                break
            batch = [train_items[i] for i in order_items[bi:bi + 64]]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            z = (x - mu) @ V  # [M,d] float32 raw PCA coords
            chunks.append(z.to(dtype=torch.float16, device="cpu"))
            total += z.shape[0]
            if bi == 0 or (bi // 64 + 1) % 32 == 0:
                log(f"token collect {total}/{args.max_tokens} elapsed={time.time()-t0:.1f}s")
    Z_cpu = torch.cat(chunks, dim=0)
    if Z_cpu.shape[0] > args.max_tokens:
        Z_cpu = Z_cpu[torch.randperm(Z_cpu.shape[0], generator=torch.Generator().manual_seed(args.seed + 2))[:args.max_tokens]]
    Z = Z_cpu.float().to(args.device)
    log(f"token collect done: {Z.shape[0]} x {Z.shape[1]} elapsed={time.time()-t0:.1f}s")

    # ---- residual VQ kmeans ----
    R = Z.clone()
    centroids = []
    for stage in range(args.stages):
        t0 = time.time()
        cent, meta = fit_kmeans(R, k=args.codebook_size, iters=args.kmeans_iters,
                                seed=args.seed + stage * 101, device=args.device, log_fn=log)
        cent = cent.to(args.device).float()
        labels = quantize_tokens(R, cent)
        R = R - cent[labels]
        centroids.append(cent.detach().cpu())
        log(f"stage {stage+1}/{args.stages} K={args.codebook_size} recon_rel={meta['recon_rel']:.4f} "
            f"res_var_rel={float((R.float() ** 2).mean().item() / (Z.float() ** 2).mean().item()):.4f} "
            f"elapsed={time.time()-t0:.1f}s")
        del labels
    centroids = torch.stack(centroids, dim=0)  # [R,K,d]

    # val token stats (using val cache, no decoder)
    val_z = []
    with torch.no_grad():
        for si in range(0, len(val_items), 64):
            batch = val_items[si:si + 64]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            val_z.append(((x - mu) @ V).float())
    Zv = torch.cat(val_z, dim=0)
    Rv = Zv.clone()
    for s in range(args.stages):
        cent = centroids[s].to(args.device)
        lab = quantize_tokens(Rv, cent)
        Rv = Rv - cent[lab]
    rec_v = (Zv - Rv) @ V.T + mu
    # recover val x for tok_rel
    val_x = []
    with torch.no_grad():
        for si in range(0, len(val_items), 64):
            batch = val_items[si:si + 64]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            val_x.append(adapter(enc).reshape(-1, 1024).float())
    Xv = torch.cat(val_x, dim=0)
    tok_var = float(Xv.var(dim=0).mean().item()) + 1e-12
    val_tok_rel = float(((Xv - rec_v) ** 2).mean().item() / tok_var)
    log(f"val tok_rel={val_tok_rel:.4f} (stages={args.stages} bits/token={args.stages*np.log2(args.codebook_size):.1f})")

    out = dict(mu=mu.cpu(), V=V.cpu(), evals=evals.cpu(),
               centroids=centroids, meta=dict(
                   vq_dim=d, codebook_size=args.codebook_size, stages=args.stages,
                   bits_per_stage=float(np.log2(args.codebook_size)),
                   bits_per_token=float(args.stages * np.log2(args.codebook_size)),
                   train_tokens=int(ntok), kmeans_tokens=int(Z.shape[0]),
                   val_tok_rel=val_tok_rel, source_ckpt=args.ft2_ckpt,
                   seed=args.seed, tag=args.tag))
    out_path = out_root / "ar" / f"rvq_pca_d{d}_k{args.codebook_size}_r{args.stages}_{args.tag}.pt"
    torch.save(out, out_path)
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(out["meta"], f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path} ({out_path.stat().st_size/1e6:.1f}MB)")
    log("RVQ BUILD DONE")


if __name__ == "__main__":
    main()
