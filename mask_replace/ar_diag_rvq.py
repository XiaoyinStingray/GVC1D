#!/usr/bin/env python3
"""Zero-training diagnostic: PCA (high-d) + residual VQ on fresh val tokens.

Checks whether offline k-means residual VQ in high-d PCA space preserves token
fidelity enough for frozen ft2 decoder (LPIPS near continuous) at low bits/token.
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
from mask_replace.ar_model import fit_kmeans, quantize_tokens


def load_cache(args, role, files):
    path = Path(args.out_root) / "ar" / "cache" / cache_key(args, files, role)
    data = torch.load(path, map_location="cpu", weights_only=False)
    log(f"{role} cache loaded: {len(data['items'])} items")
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
    p.add_argument("--tag", default="diag_rvq")
    args = p.parse_args()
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
    val_items = load_cache(args, "val", val_files)[:args.eval_items]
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
        log(f"PCA tokens={X.shape[0]}")
        for d in [64, 128, 256]:
            log(f"explained d={d}: {float(evals[:d].sum()/evals.sum()):.4f}")

    # build per-stage codebooks on all val tokens (diagnostic only)
    p_eval = [1.0 / 8, 0.25, 0.5, 1.0]
    rows = []
    for d, k in [(128, 1024), (128, 4096), (256, 4096)]:
        with torch.no_grad():
            Vd = V[:, :d].contiguous()
            Z = [((x - mu) @ Vd) for x in xs]  # raw PCA coords (euclidean = x MSE up to residual tail)
        Zstack = torch.cat([z.reshape(-1, d) for z in Z], dim=0)
        R = Zstack.clone()
        cbs = []
        for stage in range(4):
            t0 = time.time()
            cent, meta = fit_kmeans(R, k=k, iters=12, seed=args.seed + stage,
                                    device=args.device, log_fn=None)
            cent = cent.to(args.device)
            labels = quantize_tokens(R, cent)
            R = R - cent[labels]
            cbs.append(cent)
            recon = Zstack - R
            tok_rel = float(((X - ((recon @ Vd.T) + mu)) ** 2).mean().item() /
                            (X.var(dim=0).mean().item() + 1e-12))
            bits_tok = (stage + 1) * np.log2(k)
            log(f"RVQ d={d} K={k} stages={stage+1} bits_tok={bits_tok:.0f} "
                f"tok_rel={tok_rel:.4f} recon_rel={meta['recon_rel']:.4f} "
                f"elapsed={time.time()-t0:.1f}s")
            # decode p=1 and p=1/8 with this rvq reconstruction
            xs_rec = []
            for i, z in enumerate(Z):
                q = z.clone()
                rr = z.clone()
                for cent_s in cbs:
                    lab = quantize_tokens(rr, cent_s)
                    rr = rr - cent_s[lab]
                zq = z - rr
                xs_rec.append((zq @ Vd.T) + mu)
            for pval in [1.0 / 8, 0.25, 0.5, 1.0]:
                mets = []
                with torch.no_grad():
                    for i, (it, x) in enumerate(zip(val_items, xs)):
                        it["device"] = args.device
                        item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
                        if pval >= 1.0:
                            repl = (xs_rec[i] + pos.unsqueeze(0)).float()
                            def tf(mask_in, repl=repl):
                                return repl.to(dtype=mask_in.dtype)
                            pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                        else:
                            sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(args.device)
                            repl = (xs_rec[i] + pos.unsqueeze(0)).float()
                            def tf(mask_in, sel=sel, repl=repl):
                                return torch.where(sel.unsqueeze(-1), repl.to(dtype=mask_in.dtype), mask_in)
                            pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                        m = compute_metrics(metric, it["target"], pred)
                        mets.append(dict(lpips=m["lpips"], dists=m["dists"]))
                out = dict(d=d, k=k, stages=stage + 1, bits_tok=float(bits_tok),
                           tok_rel=tok_rel, p=float(pval),
                           lpips=float(np.mean([m["lpips"] for m in mets])),
                           dists=float(np.mean([m["dists"] for m in mets])))
                rows.append(out)
                log(f"RVRES d={d} K={k} R={stage+1} p={pval:.3f} lpips={out['lpips']:.5f} "
                    f"dists={out['dists']:.5f}")
    out_path = Path(args.out_root) / "results" / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), rows=rows), f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("DIAG RVQ DONE")


if __name__ == "__main__":
    main()
