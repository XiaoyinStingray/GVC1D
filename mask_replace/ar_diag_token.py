#!/usr/bin/env python3
"""Diagnostic: decompose token-space loss into projection / quantization / decoder drift.

Read-only eval on cached val items using existing checkpoints:
- ft2_289930_step100000 (proven continuous extra-token decoder)
- VP/P/Q + codebook + adapted decoder from 29076
Measures LPIPS/DISTS/tok_rel for:
- continuous x_tok, p=0 baseline
- VP continuous Q(P(x)), VP quantized Q(E[label]) (ft2 and adapted decoder)
- PCA truncated projection continuous (d=16..256)
- additive Gaussian token noise sweep (tok_rel -> LPIPS)
- whitened-PCA scalar quantization sweep (d, step) with entropy bit estimate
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
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, build_items_from_files, cast_item_for_decoder,
)
from mask_replace.ar_model import (
    load_codebook, quantize_tokens, VQEncoderProj, VQDecoderProj,
)
from mask_replace.ar_cache import cache_key


def load_cache(args, role, files):
    path = Path(args.out_root) / "ar" / "cache" / cache_key(args, files, role)
    if not path.exists():
        raise FileNotFoundError(f"cache missing: {path}")
    log(f"loading {role} cache: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    log(f"{role} cache loaded: {len(data['items'])} items")
    return data["items"]


def run_decoder(model, item, replacement, pos):
    """Evaluate decoder with all 256 mask slots replaced by replacement+pos."""
    if replacement is None:
        pred, _ = decode_with_mask_transform(model, item, item["device"], None)
        return pred
    rep = (replacement + pos.unsqueeze(0)).to(dtype=torch.float32)
    def tf(mask_in, rep=rep, pos=pos):
        return rep.to(dtype=mask_in.dtype)
    pred, _ = decode_with_mask_transform(model, item, item["device"], tf)
    return pred


def eval_variants(args, model, metric, decoder, adapter, items, pca, noise_rs,
                  scalar_cfgs):
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    # precompute continuous tokens for all items
    xs = []
    with torch.no_grad():
        for it in items:
            enc = it["enc_tokens"].to(device=device, dtype=torch.float32)
            xs.append(adapter(enc).float())
    mu, V_list, std_list, evals = pca
    V_full = V_list[0]
    std_full = std_list[0]

    def pca_recon(x, d):
        V = V_full[:, :d]
        st = std_full[:d]
        z = ((x - mu) @ V) / st
        return (z * st) @ V.T + mu, z

    def token_rel(x, xh):
        return float(((x - xh) ** 2).mean().item() /
                     ((x.reshape(-1, x.shape[-1])).var(dim=0).mean().item() + 1e-12))

    probe_defs = []
    probe_defs.append(("orig_cont", None))
    probe_defs.append(("orig_p0", "p0"))
    for d in [16, 32, 64, 128, 256]:
        probe_defs.append((f"pca_cont_d{d}", ("pca_cont", d)))
    for r in noise_rs:
        probe_defs.append((f"noise_rel_{r:g}", ("noise", r)))
    for (d, delta) in scalar_cfgs:
        probe_defs.append((f"pca_sq_d{d}_delta{delta:g}", ("sq", d, delta)))

    results = {name: [] for name, _ in probe_defs}
    results_tokrel = {}
    gen = torch.Generator(device=device).manual_seed(args.seed + 777)

    with torch.no_grad():
        for i, it in enumerate(items):
            it["device"] = device
            item_dec = cast_item_for_decoder(it, dec_dtype, device)
            x = xs[i]
            x_var = float(x.reshape(-1, x.shape[-1]).var(dim=0).mean().item()) + 1e-12
            for name, spec in probe_defs:
                if spec is None:
                    repl = x
                    trel = 0.0
                elif spec == "p0":
                    repl = None
                    trel = 1.0
                elif isinstance(spec, tuple) and spec[0] == "pca_cont":
                    d = spec[1]
                    repl, _ = pca_recon(x, d)
                    trel = token_rel(x, repl)
                elif isinstance(spec, tuple) and spec[0] == "noise":
                    r = spec[1]
                    n = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
                    n = n / (n.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-12)
                    repl = x + n * math.sqrt(r * x_var)
                    trel = token_rel(x, repl)
                elif isinstance(spec, tuple) and spec[0] == "sq":
                    d, delta = spec[1], spec[2]
                    xrec, z = pca_recon(x, d)
                    zq = torch.round(z / delta) * delta
                    repl = (zq * std_full[:d]) @ V_full[:, :d].T + mu
                    trel = token_rel(x, repl)
                else:
                    raise ValueError(spec)
                if name not in results_tokrel:
                    results_tokrel[name] = []
                results_tokrel[name].append(trel)
                pred = run_decoder(model, item_dec, repl, pos)
                m = compute_metrics(metric, it["target"], pred)
                results[name].append(dict(lpips=m["lpips"], dists=m["dists"],
                                          psnr=m["psnr"], msssim=m["msssim"]))
            if i == 0 or (i + 1) % 8 == 0:
                log(f"eval items {i+1}/{len(items)} elapsed={time.time()-t_start:.1f}s")

    out = []
    for name, _ in probe_defs:
        rows = results[name]
        lp = float(np.mean([r["lpips"] for r in rows]))
        di = float(np.mean([r["dists"] for r in rows]))
        tr = float(np.mean(results_tokrel[name]))
        out.append(dict(name=name, lpips=lp, dists=di, tok_rel=tr, n=len(rows)))
        log(f"DIAG {name:28s} lpips={lp:.5f} dists={di:.5f} tok_rel={tr:.4f}")
    return out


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
    p.add_argument("--vp_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/vp_vp2_29074_step5000.pt")
    p.add_argument("--adapt_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/adapt_cbad_29076_step5000.pt")
    p.add_argument("--codebook", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/codebook_vp_k16384_d16_trainlat_vp2_29074.pt")
    p.add_argument("--tag", default="diag_token")
    args = p.parse_args()
    global t_start
    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for q in model.parameters():
        q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters():
        q.requires_grad_(False)
    # use DLF only to satisfy signature; no cache rebuild needed if cache exists
    dlf = load_dlf(args.ckpt_root, args.device)
    train_files, val_files = collect_files(args)
    val_items = load_cache(args, "val", val_files)[:args.eval_items]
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
    log(f"loaded ft2 decoder+adapter from {args.ft2_ckpt}")

    # fit PCA on all val cache adapter tokens (diagnostic only)
    log("collecting adapter tokens for PCA...")
    chunks = []
    with torch.no_grad():
        for it in val_items:
            enc = it["enc_tokens"].to(args.device, dtype=torch.float32)
            tok = adapter(enc)
            chunks.append(tok.reshape(-1, tok.shape[-1]).float())
    X = torch.cat(chunks, dim=0)
    log(f"PCA fit tokens: {X.shape[0]} x {X.shape[1]}")
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    # cov in float32; 1024x1024
    cov = (Xc.T @ Xc) / float(X.shape[0])
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(1e-12)
    evecs = evecs[:, order]
    stds = evals.sqrt()
    tot = float(evals.sum().item())
    for d in [16, 32, 64, 128, 256]:
        log(f"PCA explained d={d}: {float(evals[:d].sum().item()/tot):.4f}")
    del chunks, X, Xc, cov
    torch.cuda.empty_cache()
    pca = (mu, [evecs], [stds], evals)

    # 1) ft2 decoder: continuous / p0 / PCA / noise / scalar quant
    log("=== ft2 decoder probes ===")
    noise_rs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    scalar_cfgs = []
    for d in [32, 64, 128, 256]:
        for delta in [0.1, 0.2, 0.4, 0.8]:
            scalar_cfgs.append((d, delta))
    rows_ft2 = eval_variants(args, model, metric, decoder, adapter, val_items,
                             pca, noise_rs, scalar_cfgs)

    # 2) existing VP P/Q + codebook paths on ft2 decoder and adapted decoder
    log("=== VP P/Q + codebook probes ===")
    codebook, cb_meta = load_codebook(args.codebook, args.device)
    proj = cb_meta["projection"]
    raw = cb_meta["raw_centroids"].to(args.device, dtype=torch.float32)
    in_dim = int(proj["in_dim"]); vq_dim = int(proj["vq_dim"])
    hidden = int(proj.get("hidden", 1024))
    proj_enc = VQEncoderProj(in_dim, vq_dim, hidden).to(args.device).float()
    proj_dec = VQDecoderProj(vq_dim, in_dim, hidden).to(args.device).float()
    proj_enc.load_state_dict(proj["enc_state_dict"], strict=True)
    proj_dec.load_state_dict(proj["dec_state_dict"], strict=True)
    proj_enc.eval(); proj_dec.eval()

    grid = decoder.grid_size; n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype

    def eval_vp_paths(tag, decoder_obj):
        rows = []
        with torch.no_grad():
            for i, it in enumerate(val_items):
                it["device"] = args.device
                item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
                enc = it["enc_tokens"].to(args.device, dtype=torch.float32)
                x = adapter(enc).float()
                z = proj_enc(x)
                qcont = proj_dec(z)
                labels = quantize_tokens(z, raw)
                qquant = proj_dec(raw[labels])
                x_var = float(x.reshape(-1, x.shape[-1]).var(dim=0).mean().item()) + 1e-12
                for vname, repl in [("vp_contQP", qcont), ("vp_quant", qquant)]:
                    trel = float(((x - repl) ** 2).mean().item() / x_var)
                    pred = run_decoder(model, item_dec, repl, pos)
                    m = compute_metrics(metric, it["target"], pred)
                    rows.append(dict(tag=tag, variant=vname, item=i, lpips=m["lpips"],
                                     dists=m["dists"], tok_rel=trel))
        out = []
        for vname in ["vp_contQP", "vp_quant"]:
            sub = [r for r in rows if r["variant"] == vname]
            out.append(dict(tag=tag, variant=vname,
                            lpips=float(np.mean([r["lpips"] for r in sub])),
                            dists=float(np.mean([r["dists"] for r in sub])),
                            tok_rel=float(np.mean([r["tok_rel"] for r in sub]))))
            log(f"DIAG {tag}/{vname:12s} lpips={out[-1]['lpips']:.5f} "
                f"dists={out[-1]['dists']:.5f} tok_rel={out[-1]['tok_rel']:.4f}")
        return out

    rows_vp_ft2 = eval_vp_paths("ft2dec", decoder)
    adapt = torch.load(args.adapt_ckpt, map_location="cpu")
    decoder.load_state_dict(adapt["decoder_state_dict"], strict=True)
    rows_vp_adapt = eval_vp_paths("adaptdec", decoder)

    # also 29076 adapt p=0 and continuous baseline on adapt decoder
    # (continuous x / p0 from adapt decoder for comparison with ft2)
    pca_dummy = pca
    rows_adapt_ref = eval_variants(args, model, metric, decoder, adapter, val_items,
                                   pca_dummy, [], [])
    log("=== adapt decoder orig_cont/p0 ===")
    for r in rows_adapt_ref:
        if r["name"] in ("orig_cont", "orig_p0"):
            log(f"DIAG adaptdec/{r['name']}: lpips={r['lpips']:.5f} dists={r['dists']:.5f}")

    out = dict(args=vars(args), ft2=rows_ft2, vp_ft2=rows_vp_ft2,
               vp_adapt=rows_vp_adapt, adapt_ref=rows_adapt_ref)
    out_path = Path(args.out_root) / "results" / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    log(f"diag saved -> {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("DIAG TOKEN DONE")


if __name__ == "__main__":
    main()
