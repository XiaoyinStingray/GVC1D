#!/usr/bin/env python3
"""Build VP-VAE offline k-means codebook from cached train latents (not FIFO queue).

Uses frozen adapter + VP projection P from a VP checkpoint and cached train
baseline items; computes z = P(adapter(enc_tokens)) over train items, runs
k-means, evaluates z_rel/active/ppl on cached val latents, and saves codebook
in the mlp_res format consumed by ar_adapt / ar_train.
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
from mask_replace.ar_model import VQEncoderProj, VQDecoderProj, quantize_tokens, fit_kmeans
from mask_replace.ar_cache import cache_key


def load_cache_items(args, role, files):
    path = Path(args.out_root) / "ar" / "cache" / cache_key(args, files, role)
    if not path.exists():
        raise FileNotFoundError(f"cache missing: {path}")
    log(f"loading {role} cache: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    log(f"{role} cache loaded: {len(data['items'])} items")
    return data["items"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="trainlat")
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/vp_vp2_29074_step5000.pt")
    p.add_argument("--out_codebook", default="")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--codebook_size", type=int, default=16384)
    p.add_argument("--kmeans_iters", type=int, default=25)
    p.add_argument("--max_tokens", type=int, default=1048576)
    p.add_argument("--eval_items", type=int, default=256)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    log(f"args: {vars(args)}")

    ckpt = torch.load(args.init_ckpt, map_location="cpu")
    ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
    width = 1024
    hidden = int(ca.get("proj_hidden", 1024))
    vq_dim = int(ca.get("vq_dim", 16))
    adapter = MaskAdapter(
        in_dim=768, out_dim=width,
        hidden=int(ca.get("adapter_hidden", 2048)),
        grid=16, use_conv=bool(ca.get("adapter_conv", 1)),
    ).to(device).float()
    adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
    adapter.eval()
    proj_enc = VQEncoderProj(width, vq_dim, hidden).to(device).float()
    proj_dec = VQDecoderProj(vq_dim, width, hidden).to(device).float()
    proj_enc.load_state_dict(ckpt["proj_enc_state_dict"], strict=True)
    proj_dec.load_state_dict(ckpt["proj_dec_state_dict"], strict=True)
    proj_enc.eval()
    proj_dec.eval()
    for q in list(adapter.parameters()) + list(proj_enc.parameters()) + list(proj_dec.parameters()):
        q.requires_grad_(False)
    log(f"loaded frozen adapter+P/Q from {args.init_ckpt}")

    train_files, val_files = collect_files(args)
    train_items = load_cache_items(args, "train", train_files)
    val_items = load_cache_items(args, "val", val_files) if val_files else []

    t0 = time.time()
    tok_chunks = []
    # train latents
    with torch.no_grad():
        for s in range(0, len(train_items), 64):
            batch = train_items[s:s + 64]
            enc = torch.cat([it["enc_tokens"].to(device=device, dtype=torch.float32)
                             for it in batch], dim=0)
            z = proj_enc(adapter(enc))
            tok_chunks.append(z.reshape(-1, z.shape[-1]).to(dtype=torch.float16, device="cpu"))
            if s == 0 or (s // 64 + 1) % 32 == 0:
                log(f"train latents {min(s+64, len(train_items))}/{len(train_items)} "
                    f"elapsed={time.time()-t0:.1f}s")
    Z_cpu = torch.cat(tok_chunks, dim=0)
    del tok_chunks
    n_all = Z_cpu.shape[0]
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if args.max_tokens > 0 and n_all > args.max_tokens:
        Z_cpu = Z_cpu[torch.randperm(n_all, generator=g)[:args.max_tokens]]
    X = Z_cpu.float().to(device)
    log(f"train latents ready: used={X.shape[0]} total={n_all} d={X.shape[1]}; kmeans K={args.codebook_size}")
    cent_cpu, meta_k = fit_kmeans(
        X, k=args.codebook_size, iters=args.kmeans_iters, seed=args.seed,
        device=device, log_fn=log)
    cent = cent_cpu.to(device).float()
    log(f"kmeans done: recon_rel={meta_k['recon_rel']:.4f} recon_mse={meta_k['recon_mse']:.5f}")

    # val z stats
    val_z = []
    with torch.no_grad():
        for s in range(0, min(len(val_items), args.eval_items), 64):
            batch = val_items[s:s + 64]
            enc = torch.cat([it["enc_tokens"].to(device=device, dtype=torch.float32)
                             for it in batch], dim=0)
            z = proj_enc(adapter(enc))
            val_z.append(z.float())
    if val_z:
        Zv = torch.cat(val_z, dim=0)  # [N,256,d]
        labels = quantize_tokens(Zv, cent)
        z_mse = ((Zv - cent[labels]) ** 2).mean().item()
        z_var = Zv.reshape(-1, Zv.shape[-1]).var(dim=0).mean().item() + 1e-12
        counts = torch.bincount(labels.reshape(-1), minlength=cent.shape[0]).float()
        active = int((counts > 0).sum().item())
        p_nz = counts[counts > 0]
        p_nz = p_nz / p_nz.sum().clamp_min(1.0)
        ppl = float(torch.exp(-(p_nz * p_nz.log()).sum()).item())
        log(f"val codebook stats: z_rel={z_mse/z_var:.4f} active={active}/{cent.shape[0]} "
            f"ppl={ppl:.0f}")
    else:
        log("no val items; skip val stats")

    # save in codebook format for ar_adapt / ar_train
    out_path = args.out_codebook
    if not out_path:
        out_path = str(Path(args.out_root) / "ar" /
                       f"codebook_vp_k{args.codebook_size}_d{vq_dim}_trainlat_{args.tag}.pt")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        raw = cent.detach().cpu().float()
        proj_centroids = proj_dec(cent).detach().cpu().float()
    projection = dict(
        type="mlp_res", in_dim=int(width), vq_dim=int(vq_dim), hidden=int(hidden),
        enc_state_dict={k: v.detach().cpu().float() for k, v in proj_enc.state_dict().items()},
        dec_state_dict={k: v.detach().cpu().float() for k, v in proj_dec.state_dict().items()},
    )
    meta = dict(k=int(raw.shape[0]), vq_dim=int(vq_dim), dim=int(width),
                target="vp_adapter_proj_enc_trainlat", source_ckpt=args.init_ckpt,
                tokens_used=int(X.shape[0]), kmeans_iters=int(args.kmeans_iters),
                kmeans_recon_rel=float(meta_k["recon_rel"]))
    if val_z:
        meta.update(val_z_rel=float(z_mse / z_var), val_active=int(active), val_ppl=float(ppl))
    torch.save(dict(centroids=proj_centroids, raw_centroids=raw,
                    projection=projection, meta=meta), out_path)
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    log(f"codebook saved: {out_path} size={(out_path.stat().st_size)/1e6:.1f}MB")
    log("AR CODEBOOK OFFLINE DONE")


if __name__ == "__main__":
    main()
