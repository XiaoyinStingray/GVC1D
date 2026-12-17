#!/usr/bin/env python3
"""Eval waterfilling-style scalar quantization in raw PCA coords (same abs step).

For independent Gaussian PCA coeffs with variance evals_i, optimal MSE scalar
quantization uses equal absolute quantization step Delta across dims (with
near-zero bits for low-variance dims handled by entropy coding). Uses train-fit
PCA artifact; reports empirical marginal entropy bits/token and val partial-p curves.
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test
from mask_replace.run import (
    DEFAULT_CKPT, DEFAULT_OUT, log, compute_metrics, decode_with_mask_transform,
    make_selection,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import MaskAdapter, collect_files, cast_item_for_decoder
from mask_replace.ar_cache import cache_key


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
    p.add_argument("--eval_items", type=int, default=64)
    p.add_argument("--ft2_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--vq_dim", type=int, default=256)
    p.add_argument("--target_bits", default="30,45,60,90,120,160,220")
    p.add_argument("--p_values", default="0.125,0.25,0.5,1.0")
    p.add_argument("--tag", default="wf_eval")
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    out_root = Path(args.out_root)

    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for q in model.parameters(): q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters(): q.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    train_files, val_files = collect_files(args)
    vpath = out_root / "ar" / "cache" / cache_key(args, val_files, "val")
    val_items = torch.load(vpath, map_location="cpu", weights_only=False)["items"][:args.eval_items]
    base_lp = [float(it["baseline_metrics"]["lpips"]) for it in val_items if it.get("baseline_metrics")]
    base_di = [float(it["baseline_metrics"]["dists"]) for it in val_items if it.get("baseline_metrics")]
    bpps = [float(it.get("baseline_bpp")) for it in val_items if it.get("baseline_bpp") is not None]
    log(f"baseline lpips={np.mean(base_lp):.5f} dists={np.mean(base_di):.5f} bpp={np.mean(bpps):.6f}")
    dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

    old_flash = ga_module._HAS_FLASH_ATTN
    ga_module._HAS_FLASH_ATTN = False
    decoder = model.decoder; decoder.float()
    ft2 = torch.load(args.ft2_ckpt, map_location="cpu")
    decoder.load_state_dict(ft2["decoder_state_dict"], strict=True)
    ca = ft2.get("args", {}) if isinstance(ft2.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=decoder.grid_size,
                          use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(ft2["adapter_state_dict"], strict=True)
    adapter.eval()
    grid = decoder.grid_size; n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype

    art = torch.load(args.artifact, map_location="cpu", weights_only=False)
    mu = art["mu"].to(args.device).float()
    V = art["V"].to(args.device).float()
    evals = art["evals"].to(args.device).float()
    d = min(args.vq_dim, V.shape[1])
    Vd = V[:, :d].contiguous()
    sig = evals[:d].clamp_min(1e-12).sqrt()
    sig_cpu = sig.cpu().numpy()
    log(f"PCA d={d} sigma top={sig_cpu[:5]} mid={sig_cpu[d//2:d//2+3]} tail={sig_cpu[-3:]}")
    with torch.no_grad():
        xs = [adapter(it["enc_tokens"].to(args.device, dtype=torch.float32)).float()
              for it in val_items]
        zs = [((x - mu) @ Vd).float() for x in xs]

    # analytic waterfilling: choose Delta for target Gaussian bits
    targets = [float(v) for v in args.target_bits.split(",")]
    deltas = []
    for R in targets:
        lo, hi = 1e-4, float(sig_cpu[0]) * 5.0
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            bits = float(np.sum(np.maximum(0.0, 0.5 * np.log2(2 * math.pi * math.e * sig_cpu**2 / (mid * mid)))))
            if bits > R:
                lo = mid
            else:
                hi = mid
        deltas.append(hi)
        log(f"target_bits={R:g} -> analytic Delta={hi:.5f}")

    results = []
    pvals = [float(v) for v in args.p_values.split(",")]
    for R, delta in zip(targets, deltas):
        delta = float(delta)
        recs = []; q_all = []; trels = []
        with torch.no_grad():
            for x, z in zip(xs, zs):
                qi = torch.round(z / delta)
                zq = qi * delta
                xr = (zq @ Vd.T) + mu
                recs.append(xr)
                q_all.append(qi.to(torch.int32).cpu())
                trels.append(float(((x - xr) ** 2).mean().item() /
                                   (x.reshape(-1, x.shape[-1]).var(dim=0).mean().item() + 1e-12)))
            bits_tok = 0.0
            for j in range(d):
                vals = torch.cat([q[:, :, j].reshape(-1) for q in q_all], dim=0)
                uniq, cnt = torch.unique(vals, return_counts=True)
                pr = cnt.float() / cnt.sum()
                bits_tok += float(-(pr * pr.log2()).sum().item())
        tok_rel = float(np.mean(trels))
        log(f"WF target={R:g} delta={delta:.5f} bits_tok_emp={bits_tok:.1f} tok_rel={tok_rel:.4f}")
        for pval in pvals:
            rows = []
            with torch.no_grad():
                for i, (it, xr) in enumerate(zip(val_items, recs)):
                    it["device"] = args.device
                    item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(args.device)
                    repl = (xr + pos.unsqueeze(0)).float()
                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1), repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                    m = compute_metrics(metric, it["target"], pred)
                    rows.append(dict(lpips=m["lpips"], dists=m["dists"]))
            n_tok = int(round(pval * n_slots))
            bits_frame = bits_tok * n_tok
            extra_bpp = bits_frame / (1280.0 * 720.0)
            row = dict(target_bits=R, delta=delta, bits_tok=bits_tok, tok_rel=tok_rel, p=pval,
                       n_tok=n_tok, bits_frame=bits_frame, extra_bpp_720p=extra_bpp,
                       lpips=float(np.mean([r["lpips"] for r in rows])),
                       dists=float(np.mean([r["dists"] for r in rows])),
                       baseline_lpips=float(np.mean(base_lp)), baseline_dists=float(np.mean(base_di)),
                       baseline_bpp=float(np.mean(bpps)))
            results.append(row)
            log(f"WFRES delta={delta:.5f} bits_tok={bits_tok:.1f} p={pval:.3f} "
                f"lpips={row['lpips']:.5f} dists={row['dists']:.5f} "
                f"extra_bpp720={extra_bpp:.5f}")
    out_path = out_root / "results" / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), results=results), f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("WF EVAL DONE")


if __name__ == "__main__":
    main()
