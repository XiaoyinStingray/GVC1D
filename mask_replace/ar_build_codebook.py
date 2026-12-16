#!/usr/bin/env python3
"""Build decoder-side shared image-token codebook (k-means) for AR predictor.

Target tokens: decoder-native target patch tokens (decoder.cond_patch_embed(target)),
width=1024, no positional embedding. Built only from progvc720 train clips.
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

from modeling.GVC1D import GVC1D
from mask_replace.run import DEFAULT_CKPT, DEFAULT_OUT, log
from mask_replace.finetune import read_clip_crop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="k1024")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--frames_per_clip", type=int, default=1)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--codebook_size", type=int, default=1024)
    p.add_argument("--kmeans_iters", type=int, default=25)
    p.add_argument("--max_tokens", type=int, default=131072)
    p.add_argument("--chunk_tokens", type=int, default=4096)
    p.add_argument("--skip_if_exists", type=int, default=1)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_root) / "ar"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"codebook_{args.tag}.pt"
    if args.skip_if_exists and out_path.exists():
        log(f"codebook already exists: {out_path}")
        return

    log(f"args: {vars(args)}")
    files = []
    for d in [args.train_part_dir] + list(args.train_extra_parts):
        fs = sorted(Path(d).glob("*.mp4"))
        log(f"files from {d}: {len(fs)}")
        files.extend(fs)
    files = files[:args.train_clips]
    log(f"using {len(files)} train clips (no test data)")

    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    decoder = model.decoder
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        log(f"loaded decoder from {args.init_ckpt} (step={ckpt.get('step', '?')})")
    decoder = decoder.to(device).float().eval()
    for q in decoder.parameters():
        q.requires_grad_(False)

    chunks = []
    t0 = time.time()
    for idx, fpath in enumerate(files):
        clip = read_clip_crop(fpath, args.frames_per_clip, args.crop, args.crop,
                              seed=args.seed * 10000 + idx)
        if clip is None:
            log(f"skip unreadable/small clip {fpath.name}")
            continue
        target = clip.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            feat = decoder.cond_patch_embed(target)  # [T,width,16,16]
            t, width, gh, gw = feat.shape
            toks = feat.reshape(t, width, gh * gw).permute(0, 2, 1).contiguous()
        chunks.append(toks.reshape(-1, width).to(dtype=torch.float16, device="cpu"))
        if (idx + 1) % 200 == 0 or idx == 0:
            log(f"extract {idx+1}/{len(files)} clips, tokens={sum(c.shape[0] for c in chunks)} "
                f"elapsed={time.time()-t0:.1f}s")
    if not chunks:
        raise RuntimeError("no readable train clips")
    X_cpu = torch.cat(chunks, dim=0)
    del chunks
    n_all = X_cpu.shape[0]
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if n_all > args.max_tokens:
        sel = torch.randperm(n_all, generator=g)[:args.max_tokens]
        X_cpu = X_cpu[sel]
    X = X_cpu.float().to(device)
    log(f"codebook kmeans: tokens_used={X.shape[0]} total={n_all} K={args.codebook_size} "
        f"iters={args.kmeans_iters} dim={X.shape[1]}")

    k = min(args.codebook_size, X.shape[0])
    init_idx = torch.randperm(X.shape[0], generator=g)[:k].to(device)
    centroids = X[init_idx].clone()
    cb_norm = (centroids * centroids).sum(dim=1)
    assign = torch.empty(X.shape[0], dtype=torch.long, device=device)
    for it in range(args.kmeans_iters):
        for s in range(0, X.shape[0], args.chunk_tokens):
            xb = X[s:s + args.chunk_tokens]
            xb_norm = (xb * xb).sum(dim=1, keepdim=True)
            dist = xb_norm + cb_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
            assign[s:s + args.chunk_tokens] = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, X)
        nonempty = counts > 0
        new_c = centroids.clone()
        new_c[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
        if (~nonempty).any():
            ridx = torch.randint(0, X.shape[0], ((~nonempty).sum().item(),), device=device)
            new_c[~nonempty] = X[ridx]
        shift = float((new_c - centroids).norm(dim=1).mean().item())
        centroids = new_c
        cb_norm = (centroids * centroids).sum(dim=1)
        if it == 0 or (it + 1) % 5 == 0 or it == args.kmeans_iters - 1:
            log(f"kmeans iter {it+1}/{args.kmeans_iters} shift={shift:.5f} "
                f"empty={(~nonempty).sum().item()} elapsed={time.time()-t0:.1f}s")

    # final assignment MSE on used tokens (sample chunks to limit memory)
    mse_sum = 0.0
    n_eval = min(X.shape[0], args.max_tokens)
    for s in range(0, n_eval, args.chunk_tokens):
        xb = X[s:s + args.chunk_tokens]
        xb_norm = (xb * xb).sum(dim=1, keepdim=True)
        dist = xb_norm + cb_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
        idx = dist.argmin(dim=1)
        mse_sum += float(((xb - centroids[idx]) ** 2).mean(dim=1).sum().item())
    recon_mse = mse_sum / n_eval
    token_var = float(X[:n_eval].var(dim=0).mean().item())
    meta = dict(
        args=vars(args), k=int(k), dim=int(centroids.shape[1]),
        tokens_total=int(n_all), tokens_used=int(X.shape[0]),
        recon_mse=recon_mse, token_var=token_var,
        recon_rel=recon_mse / max(token_var, 1e-12),
    )
    torch.save(dict(centroids=centroids.detach().cpu().float(), meta=meta), out_path)
    with open(out_dir / f"codebook_{args.tag}.meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    log(f"codebook saved: {out_path} K={k} recon_mse={recon_mse:.5f} "
        f"rel={meta['recon_rel']:.4f} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
