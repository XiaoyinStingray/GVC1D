#!/usr/bin/env python3
"""Zero-training diagnostic: partial-p rate/perceptual curve with PCA+scalar quant.

Uses proven ft2_289930_step100000 decoder+adapter, frozen. Fits PCA on val adapter
tokens (diagnostic only), scalar-quantizes whitened PCA coefficients, evaluates
partial-p replacement with deterministic slot selection, and reports empirical
zero-order scalar entropy (bits/token) alongside LPIPS/DISTS.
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
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder,
)
from mask_replace.ar_cache import cache_key


def load_cache(args, role, files):
    path = Path(args.out_root) / "ar" / "cache" / cache_key(args, files, role)
    data = torch.load(path, map_location="cpu", weights_only=False)
    log(f"{role} cache loaded: {len(data['items'])} items: {path}")
    return data["items"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--eval_items", type=int, default=64)
    p.add_argument("--ft2_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--tag", default="diag_rate")
    p.add_argument("--bit_diag", type=int, default=1)
    args = p.parse_args()
    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)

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
    train_files, val_files = collect_files(args)
    all_val = load_cache(args, "val", val_files)
    val_items = all_val[:args.eval_items]
    bpps = [float(it.get("baseline_bpp")) for it in val_items if it.get("baseline_bpp") is not None]
    log(f"baseline_bpp mean={np.mean(bpps) if bpps else -1:.6f} n={len(bpps)}")
    dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

    old_flash = ga_module._HAS_FLASH_ATTN
    ga_module._HAS_FLASH_ATTN = False
    decoder = model.decoder
    decoder.float()
    ft2 = torch.load(args.ft2_ckpt, map_location="cpu")
    decoder.load_state_dict(ft2["decoder_state_dict"], strict=True)
    ca = ft2.get("args", {}) if isinstance(ft2.get("args", {}), dict) else {}
    adapter = MaskAdapter(
        in_dim=768, out_dim=decoder.width,
        hidden=int(ca.get("adapter_hidden", 2048)),
        grid=decoder.grid_size, use_conv=bool(ca.get("adapter_conv", 1)),
    ).to(args.device).float()
    adapter.load_state_dict(ft2["adapter_state_dict"], strict=True)
    adapter.eval()
    log("loaded ft2 decoder+adapter")

    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype

    with torch.no_grad():
        xs = [adapter(it["enc_tokens"].to(args.device, dtype=torch.float32)).float()
              for it in val_items]
        X = torch.cat([x.reshape(-1, x.shape[-1]) for x in xs], dim=0)
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        cov = (Xc.T @ Xc) / float(X.shape[0])
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(1e-12)
        V = evecs[:, order]
        stds = evals.sqrt()
        log(f"PCA tokens={X.shape[0]} d_top: " + " ".join(
            f"{d}={float(evals[:d].sum().item()/evals.sum().item()):.4f}"
            for d in [16, 32, 64, 128, 256]))

    def pca_quant_all(d, delta):
        outs, trels = [], []
        qs = []
        with torch.no_grad():
            Vd = V[:, :d].contiguous(); st = stds[:d]
            for x in xs:
                z = ((x - mu) @ Vd) / st
                zq = torch.round(z / delta) * delta
                qs.append(torch.round(z / delta).long())
                xrec = (zq * st) @ Vd.T + mu
                outs.append(xrec)
                trels.append(float(((x - xrec) ** 2).mean().item() /
                                   (x.reshape(-1, x.shape[-1]).var(dim=0).mean().item() + 1e-12)))
            # empirical marginal entropy over e.g. first 8 items for speed
            if args.bit_diag:
                bits_tok = 0.0
                for j in range(d):
                    vals = torch.cat([q[:8, :, j].reshape(-1) for q in qs], dim=0)
                    uniq, cnt = torch.unique(vals, return_counts=True)
                    pr = cnt.float() / cnt.sum()
                    bits_tok += float(-(pr * pr.log2()).sum().item())
            else:
                bits_tok = float(d * max(0.0, 0.5 * math.log2(2 * math.pi * math.e / (delta * delta))))
        return outs, float(np.mean(trels)), bits_tok

    p_values = [0.0, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2, 1.0]
    results = []

    def eval_curve(name, repls, bits_tok=0.0, tok_rel=0.0):
        with torch.no_grad():
            for pval in p_values:
                rows = []
                for i, (it, x) in enumerate(zip(val_items, xs)):
                    it["device"] = args.device
                    item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
                    if pval <= 0.0:
                        pred, _ = decode_with_mask_transform(model, item_dec, args.device, None)
                    else:
                        sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(args.device)
                        repl = (repls[i] + pos.unsqueeze(0)).to(dtype=torch.float32)

                        def tf(mask_in, sel=sel, repl=repl):
                            return torch.where(sel.unsqueeze(-1), repl.to(dtype=mask_in.dtype), mask_in)

                        pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                    m = compute_metrics(metric, it["target"], pred)
                    rows.append(dict(lpips=m["lpips"], dists=m["dists"]))
                n_tok = max(0, int(round(pval * n_slots)))
                bits_frame = bits_tok * n_tok
                extra_bpp_720p = bits_frame / (1280.0 * 720.0)
                row = dict(name=name, p=float(pval), lpips=float(np.mean([r["lpips"] for r in rows])),
                           dists=float(np.mean([r["dists"] for r in rows])),
                           bits_tok=bits_tok, n_tok=n_tok, bits_frame=bits_frame,
                           extra_bpp_720p=extra_bpp_720p, tok_rel=tok_rel)
                results.append(row)
                log(f"RATE {name:22s} p={pval:.4f} lpips={row['lpips']:.5f} "
                    f"dists={row['dists']:.5f} tokrel={tok_rel:.4f} bits_tok={bits_tok:.1f} "
                    f"bframe={bits_frame:.0f} extra_bpp720={extra_bpp_720p:.5f}")

    eval_curve("continuous", xs, 0.0, 0.0)
    configs = [(32, 0.4), (64, 0.4), (64, 0.8),
               (128, 0.4), (128, 0.8), (256, 0.4)]
    for (d, delta) in configs:
        outs, trel, btok = pca_quant_all(d, delta)
        eval_curve(f"pca{d}_sq{delta}", outs, btok, trel)

    out_path = Path(args.out_root) / "results" / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), baseline_bpp=float(np.mean(bpps)) if bpps else None,
                       results=results), f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("DIAG RATE DONE")


if __name__ == "__main__":
    main()
