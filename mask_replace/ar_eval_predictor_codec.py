#!/usr/bin/env python3
"""No-training eval: predictor-coded hard tokens, untransmitted slots stay mask.

Runs Stage2 predictor hard-selection rollout for 8 steps; snapshots after K=1,2,4,8
sets. Decodes with QADA decoder replacing ONLY transmitted slots; reports
cumulative predictor bits/token, extra bpp, LPIPS/DISTS.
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
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import MaskAdapter, collect_files, cast_item_for_decoder
from mask_replace.ar_cache import cache_key
from mask_replace.ar_model import build_predictor_inputs, _select_topk_per_row
from mask_replace.ar_scalar_train import ScalarSetPredictor, precompute_q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="pred_codec_eval")
    p.add_argument("--pred_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/pred_scalar_29115_s2_step5000.pt")
    p.add_argument("--qada_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/qada_29100_step10000.pt")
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
    p.add_argument("--eval_items", type=int, default=64)
    p.add_argument("--n_steps", type=int, default=8)
    p.add_argument("--snap_k", nargs="+", type=int, default=[1, 2, 4, 8])
    args = p.parse_args()
    global t_start
    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    out_root = Path(args.out_root)
    log(f"args: {vars(args)}")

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
    qck = torch.load(args.qada_ckpt, map_location="cpu")
    decoder.load_state_dict(qck["decoder_state_dict"], strict=True)
    ca = qck.get("args", {}) if isinstance(qck.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=decoder.grid_size,
                          use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(qck["adapter_state_dict"], strict=True)
    adapter.eval()
    for q in adapter.parameters(): q.requires_grad_(False)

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
    log(f"loaded predictor {args.pred_ckpt} step={pck.get('step','?')} params={sum(p.numel() for p in predictor.parameters())/1e6:.2f}M")

    q_val = precompute_q(adapter, val_items, mu, Vd, st, args.delta,
                         lo_t, hi_t, args.device, "val", log)
    grid = decoder.grid_size; n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype

    rows = []
    with torch.no_grad():
        for i, item in enumerate(val_items):
            item_dec = cast_item_for_decoder(item, dec_dtype, args.device)
            q_gt = q_val[i:i + 1].to(args.device, dtype=torch.float32)
            latent, cond_x = build_predictor_inputs(decoder, item, args.device)
            cur_q = torch.zeros_like(q_gt)
            revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=args.device)
            total_bits = 0.0
            steps_left = args.n_steps
            for t in range(args.n_steps):
                remaining = ~revealed
                rem_count = remaining.sum(dim=-1)
                if int(rem_count.max().item()) == 0:
                    break
                logits = predictor(latent, cond_x, cur_q, revealed)
                bits, ent = predictor.nll_entropy_bits(logits, q_gt)
                k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                score = ent.masked_fill(~remaining, -1e9)
                sel = _select_topk_per_row(score, remaining, k_rows)
                total_bits += float(bits[sel].sum().item())
                cur_q = torch.where(sel.unsqueeze(-1), q_gt, cur_q)
                revealed = revealed | sel
                steps_left -= 1
                if (t + 1) in args.snap_k:
                    kstep = t + 1
                    repl_all = predictor.reconstruct(cur_q)
                    repl = (repl_all + pos.unsqueeze(0)).float()
                    # replace ONLY revealed slots; unrevealed stay mask
                    def tf(mask_in, revealed=revealed, repl=repl):
                        return torch.where(revealed.unsqueeze(-1), repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    n_trans = int(revealed.sum().item())
                    row = dict(item=i, k_steps=kstep, transmitted_tokens=n_trans,
                               bits_total=total_bits,
                               bits_per_transmitted=total_bits / max(1, n_trans),
                               extra_bpp_720p=total_bits / (1280.0 * 720.0),
                               lpips=m["lpips"], dists=m["dists"])
                    rows.append(row)
            if i == 0 or (i + 1) % 16 == 0:
                log(f"eval {i+1}/{len(val_items)} elapsed={time.time()-t_start:.1f}s")
    for kv in args.snap_k:
        sub = [r for r in rows if r["k_steps"] == kv]
        if not sub:
            continue
        log(f"PREDCODEC K={kv}/{args.n_steps} n={len(sub)} "
            f"trans={np.mean([r['transmitted_tokens'] for r in sub]):.0f} "
            f"bits={np.mean([r['bits_total'] for r in sub]):.1f} "
            f"bits_tok={np.mean([r['bits_per_transmitted'] for r in sub]):.1f} "
            f"extra_bpp720={np.mean([r['extra_bpp_720p'] for r in sub]):.6f} "
            f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
            f"dists={np.mean([r['dists'] for r in sub]):.5f}")
    out_path = out_root / "results" / f"ar_pred_codec_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), baseline_lpips=float(np.mean(base_lp)),
                       baseline_dists=float(np.mean(base_di)),
                       baseline_bpp=float(np.mean(bpps)), rows=rows),
                  f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("PRED CODEC EVAL DONE")


if __name__ == "__main__":
    main()
