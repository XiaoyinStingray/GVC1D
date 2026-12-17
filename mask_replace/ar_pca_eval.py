#!/usr/bin/env python3
"""Zero-training eval of train-fit PCA + scalar quantization on val cache.

Loads PCA artifact (mu,V,evals) built from train tokens, scalar-quantizes whitened
PCA coefficients with per-config (d, delta), evaluates partial-p curves with
frozen ft2 decoder, reports empirical marginal entropy bits/token.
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
    p.add_argument("--configs", default="64:0.8,64:1.2,64:1.6,128:0.8,128:1.2,128:1.6,128:2.4")
    p.add_argument("--p_values", default="0.125,0.25,0.5,1.0")
    p.add_argument("--tag", default="pca_scalar")
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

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
    bpps = [float(it.get("baseline_bpp")) for it in val_items if it.get("baseline_bpp") is not None]
    base_lp = [float(it["baseline_metrics"]["lpips"]) for it in val_items if it.get("baseline_metrics")]
    base_di = [float(it["baseline_metrics"]["dists"]) for it in val_items if it.get("baseline_metrics")]
    log(f"baseline metrics: lpips={np.mean(base_lp):.5f} dists={np.mean(base_di):.5f} "
        f"bpp={np.mean(bpps):.6f}")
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
    stds_full = evals.clamp_min(1e-12).sqrt()
    log(f"loaded PCA artifact {args.artifact} V={tuple(V.shape)}")

    with torch.no_grad():
        xs = [adapter(it["enc_tokens"].to(args.device, dtype=torch.float32)).float()
              for it in val_items]

    results = []
    for cfg_s in args.configs.split(","):
        d_s, delta_s = cfg_s.split(":")
        d = int(d_s); delta = float(delta_s)
        Vd = V[:, :d].contiguous(); st = stds_full[:d]
        recs = []
        q_all = []
        trels = []
        with torch.no_grad():
            for x in xs:
                z = ((x - mu) @ Vd) / st
                qi = torch.round(z / delta)
                zq = qi * delta
                xr = (zq * st) @ Vd.T + mu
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
        log(f"CFG d={d} delta={delta} tok_rel={tok_rel:.4f} bits_tok_marginal={bits_tok:.1f}")
        for pval in [float(v) for v in args.p_values.split(",")]:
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
            row = dict(d=d, delta=delta, tok_rel=tok_rel, bits_tok=bits_tok, p=pval,
                       n_tok=n_tok, bits_frame=bits_frame, extra_bpp_720p=extra_bpp,
                       lpips=float(np.mean([r["lpips"] for r in rows])),
                       dists=float(np.mean([r["dists"] for r in rows])),
                       baseline_lpips=float(np.mean(base_lp)), baseline_dists=float(np.mean(base_di)),
                       baseline_bpp=float(np.mean(bpps)))
            results.append(row)
            log(f"PCARES d={d} delta={delta:g} p={pval:.3f} lpips={row['lpips']:.5f} "
                f"dists={row['dists']:.5f} bits_tok={bits_tok:.1f} bframe={bits_frame:.0f} "
                f"extra_bpp720={extra_bpp:.5f}")
    out_path = out_root / "results" / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), baseline_lpips=float(np.mean(base_lp)),
                       baseline_dists=float(np.mean(base_di)),
                       baseline_bpp=float(np.mean(bpps)), results=results),
                  f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("PCA SCALAR EVAL DONE")


if __name__ == "__main__":
    main()
