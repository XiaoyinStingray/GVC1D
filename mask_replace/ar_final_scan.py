#!/usr/bin/env python3
"""Final mask-fill scan vs original GVC-1D on val / HEVC-B / UVG.

Frozen QADA decoder + train PCA delta=1.6 + predictor s2_step5000.
For each item (tile batch B=1 for val crop; B=nH*nW for full-res frames):
- baseline_metrics/baseline_bpp are original GVC-1D trajectory results.
- Run 8-step hard selection rollout once; snapshot at K in {1,2,4,8} sets:
  revealed slots get GT quantized tokens, unrevealed stay decoder mask.
  Bits = predictor NLL (ideal arithmetic code length) cumulative for transmitted
  tokens; extra_bpp = bits / (B * 256 * 256) (same bpp denominator as codec).
- Also evaluate K=0 (QADA decoder p=0) as codec p0.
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
    parse_int_list,
)
from mask_replace.finetune import load_dlf, build_test_cache
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder,
)
from mask_replace.ar_cache import cache_key
from mask_replace.ar_model import build_predictor_inputs, _select_topk_per_row
from mask_replace.ar_scalar_train import ScalarSetPredictor


def quantize_item(adapter, enc_tokens, mu, Vd, st, delta, lo_t, hi_t, device, d):
    enc = enc_tokens.to(device=device, dtype=torch.float32)
    if enc.dim() == 2:
        enc = enc.unsqueeze(0)
    with torch.no_grad():
        B = enc.shape[0]
        x = adapter(enc).reshape(B * enc.shape[1], 1024).float()
        z = ((x - mu) @ Vd) / st
        q = torch.round(z / delta).to(torch.long)
        lo_dev = lo_t.to(device).view(1, d)
        hi_dev = hi_t.to(device).view(1, d)
        n_clip = int(((q < lo_dev) | (q > hi_dev)).sum().item())
        q = torch.clamp(q, lo_dev, hi_dev).to(torch.float32)
        q = q.reshape(B, enc.shape[1], d)
        xq = (((q * delta) * st) @ Vd.T) + mu
    return q, xq, n_clip


def build_predictor_inputs_dtype(decoder, item, device):
    dtype = next(decoder.parameters()).dtype
    z = item["z"].to(device=device, dtype=dtype)
    n, c, h, w = z.shape
    x = z.reshape(n, c * h, w).permute(0, 2, 1)
    latent = decoder.decoder_embed(x)
    latent = latent + decoder.latent_token_positional_embedding[:w].to(dtype)
    cond = {}
    for k, v in item["cond"].items():
        cond[k] = v.to(device=device, dtype=dtype) if torch.is_tensor(v) else v
    cond_x = decoder.apply_feature_adaptor(cond, item["fa_idx"], item["stack_shape"])
    return latent.float(), cond_x.float()


def eval_items(args, model, metric, decoder, adapter, predictor, items, mu, Vd, st,
               delta, lo_t, hi_t, d, dataset_name, k_snap, n_steps=8, max_items=0):
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    rows = []
    if max_items and max_items > 0:
        items_use = items[:max_items]
    else:
        items_use = items
    t0 = time.time()
    n_clip_total = 0
    for i, item in enumerate(items_use):
        enc = item["enc_tokens"]
        if enc.dim() == 2:
            enc = enc.unsqueeze(0)
        q_gt, xq_gt, nclip = quantize_item(adapter, enc, mu, Vd, st, delta,
                                           lo_t, hi_t, device, d)
        n_clip_total += nclip
        B = q_gt.shape[0]
        item_dec = cast_item_for_decoder(item, dec_dtype, device)
        latent, cond_x = build_predictor_inputs_dtype(decoder, item, device)
        baseline_bpp = float(item.get("baseline_bpp", 0.0))
        bm = item.get("baseline_metrics", {}) or {}
        base_row = dict(dataset=dataset_name, item=i, clip=item.get("clip"),
                        qp=item.get("qp"), frame=item.get("frame_idx"),
                        baseline_bpp=baseline_bpp,
                        baseline_lpips=float(bm.get("lpips", -1)),
                        baseline_dists=float(bm.get("dists", -1)),
                        baseline_psnr=float(bm.get("psnr", 0)),
                        baseline_msssim=float(bm.get("msssim", 0)),
                        n_tiles=int(B))
        # K=0: no replacement (QADA decoder p0)
        with torch.no_grad():
            pred, _ = decode_with_mask_transform(model, item_dec, device, None)
        m = compute_metrics(metric, item["target"], pred)
        rows.append(dict(**base_row, K=0, transmitted_tokens=0, bits_total=0.0,
                         extra_bpp=0.0, total_bpp=baseline_bpp,
                         lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                         msssim=m["msssim"]))

        context_x = torch.zeros(B, n_slots, decoder.width, device=device, dtype=torch.float32)
        revealed = torch.zeros(B, n_slots, dtype=torch.bool, device=device)
        bits_cum = torch.zeros(B, dtype=torch.float32, device=device)
        with torch.no_grad():
            steps_left = n_steps
            for t in range(n_steps):
                remaining = ~revealed
                rem_count = remaining.sum(dim=-1)
                if int(rem_count.max().item()) == 0:
                    break
                logits = predictor.forward_with_slots(latent, cond_x, context_x, revealed)
                bits, ent = predictor.nll_entropy_bits(logits, q_gt)
                k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                score = ent.masked_fill(~remaining, -1e9)
                sel = _select_topk_per_row(score, remaining, k_rows)
                bits_cum = bits_cum + (bits * sel).sum(dim=1)
                context_x = torch.where(sel.unsqueeze(-1), xq_gt, context_x)
                revealed = revealed | sel
                steps_left -= 1
                kval = t + 1
                if kval in k_snap:
                    hard_repl = (xq_gt + pos.unsqueeze(0)).float()
                    def tf(mask_in, revealed=revealed, hard_repl=hard_repl):
                        return torch.where(revealed.unsqueeze(-1),
                                           hard_repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    bits_total = float(bits_cum.sum().item())
                    extra_bpp = bits_total / (float(B) * 256.0 * 256.0)
                    n_trans = int(revealed.sum().item())
                    rows.append(dict(**base_row, K=kval, transmitted_tokens=n_trans,
                                     bits_total=bits_total, extra_bpp=extra_bpp,
                                     total_bpp=baseline_bpp + extra_bpp,
                                     lpips=m["lpips"], dists=m["dists"],
                                     psnr=m["psnr"], msssim=m["msssim"]))
        if i == 0 or (i + 1) % 8 == 0:
            log(f"SCAN {dataset_name} {i+1}/{len(items_use)} elapsed={time.time()-t0:.1f}s")
    log(f"SCAN {dataset_name} done items={len(items_use)} clipped_values={n_clip_total} "
        f"elapsed={time.time()-t0:.1f}s")
    return rows


def summarize(dataset, rows):
    out = dict(dataset=dataset, n_items=len(set(r["item"] for r in rows)),
               original=dict(), maskfill=dict(), per_qp=dict())
    # original points per qp (same items, baseline metrics)
    items_seen = {}
    for r in rows:
        if r["K"] == 0:
            items_seen[r["item"]] = r
    base_rows = list(items_seen.values())
    qps = sorted(set(r["qp"] for r in base_rows if r["qp"] is not None))
    for qp in qps:
        sub = [r for r in base_rows if r["qp"] == qp]
        out["per_qp"][str(qp)] = dict(
            n=len(sub),
            bpp=float(np.mean([r["baseline_bpp"] for r in sub])),
            lpips=float(np.mean([r["baseline_lpips"] for r in sub])),
            dists=float(np.mean([r["baseline_dists"] for r in sub])),
            psnr=float(np.mean([r["baseline_psnr"] for r in sub])),
            msssim=float(np.mean([r["baseline_msssim"] for r in sub])))
    out["original"] = dict(
        n=len(base_rows),
        bpp=float(np.mean([r["baseline_bpp"] for r in base_rows])),
        lpips=float(np.mean([r["baseline_lpips"] for r in base_rows])),
        dists=float(np.mean([r["baseline_dists"] for r in base_rows])),
        psnr=float(np.mean([r["baseline_psnr"] for r in base_rows])),
        msssim=float(np.mean([r["baseline_msssim"] for r in base_rows])))
    for K in sorted(set(r["K"] for r in rows)):
        sub = [r for r in rows if r["K"] == K]
        if not sub:
            continue
        out["maskfill"][str(K)] = dict(
            n=len(sub),
            total_bpp=float(np.mean([r["total_bpp"] for r in sub])),
            extra_bpp=float(np.mean([r["extra_bpp"] for r in sub])),
            baseline_bpp=float(np.mean([r["baseline_bpp"] for r in sub])),
            bits_total=float(np.mean([r["bits_total"] for r in sub])),
            transmitted_tokens=float(np.mean([r["transmitted_tokens"] for r in sub])),
            lpips=float(np.mean([r["lpips"] for r in sub])),
            dists=float(np.mean([r["dists"] for r in sub])),
            psnr=float(np.mean([r["psnr"] for r in sub])),
            msssim=float(np.mean([r["msssim"] for r in sub])))
    log(f"SUMMARY {dataset} ORIGINAL bpp={out['original']['bpp']:.6f} "
        f"lpips={out['original']['lpips']:.5f} dists={out['original']['dists']:.5f}")
    for qp in qps:
        v = out["per_qp"][str(qp)]
        log(f"SUMMARY {dataset} ORIG_QP qp={qp} bpp={v['bpp']:.6f} lpips={v['lpips']:.5f} "
            f"dists={v['dists']:.5f}")
    for K, v in out["maskfill"].items():
        log(f"SUMMARY {dataset} MASKFILL K={K} total_bpp={v['total_bpp']:.6f} "
            f"extra_bpp={v['extra_bpp']:.6f} bits={v['bits_total']:.1f} "
            f"lpips={v['lpips']:.5f} dists={v['dists']:.5f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="final_scan")
    p.add_argument("--datasets", nargs="+", default=["val", "HEVC_B", "UVG"])
    p.add_argument("--qada_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/qada_29100_step10000.pt")
    p.add_argument("--pred_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/pred_scalar_29115_s2_step5000.pt")
    p.add_argument("--artifact", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--tables", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/scalar_entropy_tables_scalar_bs_v1.pt")
    p.add_argument("--delta", type=float, default=1.6)
    p.add_argument("--vq_dim", type=int, default=64)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--eval_clips", default="0-4")
    p.add_argument("--eval_frames", default="1-4")
    p.add_argument("--eval_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--eval_k", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--val_items", type=int, default=256)
    p.add_argument("--max_test_items", type=int, default=0)
    p.add_argument("--reuse_test_cache", type=int, default=1)
    p.add_argument("--half_decoder_test", type=int, default=1)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    cache_dir = out_root / "ar" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for q in model.parameters(): q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters(): q.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    # prebuild test caches with ORIGINAL GVC1D model (half) before swapping decoder
    train_files, val_files = collect_files(args)
    test_cache_paths = {}
    for ds in args.datasets:
        if ds == "val":
            continue
        targs = argparse.Namespace(**vars(args))
        targs.eval_dataset = ds
        targs.eval_clips = parse_int_list([args.eval_clips])
        targs.eval_frames = parse_int_list([args.eval_frames])
        qkey = "-".join(str(v) for v in args.eval_qps)
        cpath = cache_dir / f"test_{ds}_clips{args.eval_clips}_frames{args.eval_frames}_q{qkey}.pt"
        test_cache_paths[ds] = cpath
        if args.reuse_test_cache and cpath.exists():
            log(f"test cache exists: {cpath}")
        else:
            log(f"building test cache dataset={ds} clips={targs.eval_clips} frames={targs.eval_frames} qps={args.eval_qps}")
            cache = build_test_cache(targs, model, dlf, metric, args.device)
            log(f"saving test cache {cpath}")
            torch.save(cache, cpath)
            del cache
            torch.cuda.empty_cache()
    dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

    decoder = model.decoder
    decoder.float()
    qck = torch.load(args.qada_ckpt, map_location="cpu")
    decoder.load_state_dict(qck["decoder_state_dict"], strict=True)
    if args.half_decoder_test and any(ds != "val" for ds in args.datasets):
        decoder.half()
    ca = qck.get("args", {}) if isinstance(qck.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=decoder.grid_size,
                          use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(qck["adapter_state_dict"], strict=True)
    adapter.eval()
    for q in adapter.parameters(): q.requires_grad_(False)
    old_flash = ga_module._HAS_FLASH_ATTN
    if args.half_decoder_test and any(ds != "val" for ds in args.datasets):
        ga_module._HAS_FLASH_ATTN = old_flash
    else:
        ga_module._HAS_FLASH_ATTN = False
    log(f"loaded QADA decoder+adapter from {args.qada_ckpt} "
        f"decoder_dtype={next(decoder.parameters()).dtype} "
        f"flash={ga_module._HAS_FLASH_ATTN}")

    art = torch.load(args.artifact, map_location="cpu", weights_only=False)
    mu = art["mu"].to(args.device).float()
    V = art["V"].to(args.device).float()
    evals = art["evals"].to(args.device).float()
    st_full = evals.clamp_min(1e-12).sqrt()
    d = min(args.vq_dim, V.shape[1])
    Vd = V[:, :d].contiguous(); st = st_full[:d].contiguous()
    tab = torch.load(args.tables, map_location="cpu", weights_only=False)["tables"][str(args.delta)]
    lo_list = list(tab["lo"]); hi_list = list(tab["hi"])
    lo_t = torch.tensor(lo_list, dtype=torch.long); hi_t = torch.tensor(hi_list, dtype=torch.long)
    max_bins = int((hi_t - lo_t + 1).max().item())

    pck = torch.load(args.pred_ckpt, map_location="cpu")
    pa = pck.get("args", {})
    predictor = ScalarSetPredictor(
        width=decoder.width, n_slots=decoder.grid_size ** 2, n_latent=32,
        vq_dim=d, max_bins=max_bins,
        n_self_layers=int(pa.get("self_layers", 4)),
        n_heads=int(pa.get("heads", 8)),
        mlp_ratio=float(pa.get("mlp_ratio", 2.0)),
    ).to(args.device).float()
    predictor.load_state_dict(pck["predictor_state_dict"], strict=True)
    predictor.eval()
    for q in predictor.parameters(): q.requires_grad_(False)
    log(f"loaded predictor {args.pred_ckpt} step={pck.get('step','?')}")

    all_rows = []
    all_summaries = {}
    for ds in args.datasets:
        if ds == "val":
            items = torch.load(cache_dir / cache_key(args, val_files, "val"),
                               map_location="cpu", weights_only=False)["items"]
            if args.val_items > 0:
                items = items[:args.val_items]
            log(f"VAL items={len(items)}")
        else:
            cpath = test_cache_paths[ds]
            log(f"loading test cache {cpath}")
            cache = torch.load(cpath, map_location="cpu", weights_only=False)
            items = [cache[k] for k in sorted(cache.keys())]
            if args.max_test_items > 0:
                items = items[:args.max_test_items]
            log(f"{ds} items={len(items)}")
        rows = eval_items(args, model, metric, decoder, adapter, predictor, items,
                          mu, Vd, st, args.delta, lo_t, hi_t, d, ds, args.eval_k,
                          n_steps=8, max_items=0)
        summ = summarize(ds, rows)
        all_rows.extend(rows)
        all_summaries[ds] = summ
        sp = out_root / "results" / f"ar_{args.tag}_{ds}.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), summary=summ, rows=rows), f,
                      indent=2, ensure_ascii=False, default=str)
        log(f"saved {sp}")
        del items, rows
        torch.cuda.empty_cache()

    sp = out_root / "results" / f"ar_{args.tag}_all.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), summaries=all_summaries), f,
                  indent=2, ensure_ascii=False, default=str)
    log(f"ALL DONE saved {sp}")
    ga_module._HAS_FLASH_ATTN = old_flash


if __name__ == "__main__":
    main()
