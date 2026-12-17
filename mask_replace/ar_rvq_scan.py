#!/usr/bin/env python3
"""Offline capacity scan for residual VQ on train adapter PCA tokens.

Loads train/val adapter tokens (cached), fits RVQ with several (K,R) budgets,
reports val tok_rel after each stage. No gradient training.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from mask_replace.run import DEFAULT_CKPT, DEFAULT_OUT, log
from mask_replace.finetune_big import MaskAdapter, collect_files
from mask_replace.ar_cache import cache_key
from mask_replace.ar_model import fit_kmeans, quantize_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--artifact", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--ft2_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--max_tokens", type=int, default=1000000)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--tag", default="scan_v1")
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    art = torch.load(args.artifact, map_location="cpu", weights_only=False)
    mu = art["mu"].to(args.device).float()
    V = art["V"].to(args.device).float()
    log(f"loaded PCA artifact: mu={tuple(mu.shape)} V={tuple(V.shape)} meta={art.get('meta', {})}")

    ft2 = torch.load(args.ft2_ckpt, map_location="cpu")
    ca = ft2.get("args", {}) if isinstance(ft2.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=1024,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=16, use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(ft2["adapter_state_dict"], strict=True)
    adapter.eval()
    for q in adapter.parameters():
        q.requires_grad_(False)

    train_files, val_files = collect_files(args)
    cache_dir = out_root / "ar" / "cache"
    tpath = cache_dir / cache_key(args, train_files, "train")
    vpath = cache_dir / cache_key(args, val_files, "val")
    t0 = time.time()
    log(f"loading train cache {tpath}")
    train_items = torch.load(tpath, map_location="cpu", weights_only=False)["items"]
    log(f"train cache loaded {len(train_items)} items in {time.time()-t0:.1f}s")
    t0 = time.time()
    log(f"loading val cache {vpath}")
    val_items = torch.load(vpath, map_location="cpu", weights_only=False)["items"]
    log(f"val cache loaded {len(val_items)} items in {time.time()-t0:.1f}s")

    # collect train z tokens
    t0 = time.time()
    chunks = []
    total = 0
    order = torch.randperm(len(train_items), generator=torch.Generator().manual_seed(args.seed + 1)).tolist()
    with torch.no_grad():
        for bi in range(0, len(order), 64):
            if total >= args.max_tokens:
                break
            batch = [train_items[i] for i in order[bi:bi + 64]]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            z = (x - mu) @ V
            chunks.append(z.to(dtype=torch.float16, device="cpu"))
            total += z.shape[0]
    Z = torch.cat(chunks, dim=0)
    if Z.shape[0] > args.max_tokens:
        Z = Z[torch.randperm(Z.shape[0], generator=torch.Generator().manual_seed(args.seed + 2))[:args.max_tokens]]
    Z = Z.float().to(args.device)
    log(f"train z ready {tuple(Z.shape)} elapsed={time.time()-t0:.1f}s")

    # val tokens X, Z
    with torch.no_grad():
        vx, vz = [], []
        for si in range(0, len(val_items), 64):
            batch = val_items[si:si + 64]
            enc = torch.cat([it["enc_tokens"].to(args.device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            vx.append(x)
            vz.append((x - mu) @ V)
        Xv = torch.cat(vx, dim=0)
        Zv = torch.cat(vz, dim=0)
    val_var = float(Xv.var(dim=0).mean().item()) + 1e-12
    # PCA tail residual error baseline
    rec_cont = Zv @ V.T + mu
    tail_rel = float(((Xv - rec_cont) ** 2).mean().item() / val_var)
    log(f"val PCA d={V.shape[1]} continuous tail tok_rel={tail_rel:.5f}")

    configs = [(16384, 4), (8192, 6), (4096, 8)]
    out = []
    for (K, Rmax) in configs:
        t0 = time.time()
        R = Z.clone()
        Rv = Zv.clone()
        for stage in range(Rmax):
            cent, meta = fit_kmeans(R, k=K, iters=args.iters, seed=args.seed + stage * 31 + K,
                                    device=args.device, log_fn=None)
            cent = cent.to(args.device).float()
            lab = quantize_tokens(R, cent)
            R = R - cent[lab]
            labv = quantize_tokens(Rv, cent)
            Rv = Rv - cent[labv]
            rec = Zv - Rv
            tok_rel = tail_rel + float(((Zv - rec) ** 2).mean().item() / val_var)
            bits = (stage + 1) * np.log2(K)
            row = dict(K=K, stage=stage + 1, bits_tok=float(bits), val_tok_rel=tok_rel,
                       elapsed=time.time() - t0)
            out.append(row)
            log(f"SCAN K={K} R={stage+1} bits={bits:.0f} val_tok_rel={tok_rel:.4f} elapsed={time.time()-t0:.1f}s")
            del lab, labv
        del R, Rv
        torch.cuda.empty_cache()

    out_path = out_root / "results" / f"rvq_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), tail_rel=tail_rel, rows=out), f, indent=2, ensure_ascii=False)
    log(f"saved {out_path}")
    log("RVQ SCAN DONE")


if __name__ == "__main__":
    main()
