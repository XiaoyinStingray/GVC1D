#!/usr/bin/env python3
"""Real arithmetic bitstream + bpp eval for QADA + train-fitted scalar quant tables.

- Builds per-dim quantized-symbol probability tables from train adapter tokens.
- Encodes/decodes scalar-quantized PCA token codes with a 32-bit arithmetic coder.
- Verifies bitstream round-trip and reports true bits/token + extra bpp
  (720p pixel denominator) and val LPIPS/DISTS on frozen QADA decoder.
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
from mask_replace.ar_arith import ArithmeticEncoder, ArithmeticDecoder


TOTAL = 1 << 15


def quantize_z(z, delta):
    return torch.round(z / delta).to(torch.int32)


def build_tables(adapter, train_items, mu, Vd, st, delta, n_items, device, log_fn):
    t0 = time.time()
    qs = []
    with torch.no_grad():
        for bi in range(0, min(n_items, len(train_items)), 64):
            batch = train_items[bi:bi + 64]
            enc = torch.cat([it["enc_tokens"].to(device, dtype=torch.float32) for it in batch], dim=0)
            x = adapter(enc).reshape(-1, 1024).float()
            z = ((x - mu) @ Vd) / st
            q = quantize_z(z, delta).cpu()
            qs.append(q)
    Q = torch.cat(qs, dim=0).to(torch.int16)  # [M, d]
    d = Q.shape[1]
    lo = Q.min(dim=0).values.long()
    hi = Q.max(dim=0).values.long()
    margin = 4
    lo = lo - margin
    hi = hi + margin
    freqs = []
    cums = []
    for j in range(d):
        lj = int(lo[j].item()); hj = int(hi[j].item()); nb = hj - lj + 1
        col = Q[:, j].long() - lj
        valid = (col >= 0) & (col < nb)
        cnt = torch.bincount(col[valid], minlength=nb).double() + 1.0
        p = cnt / cnt.sum()
        f = torch.clamp(torch.round(p * TOTAL), min=1).long()
        # adjust sum to TOTAL
        diff = int(f.sum().item()) - TOTAL
        if diff > 0:
            # subtract from largest entries without dropping below 1
            order = torch.argsort(f, descending=True)
            for idx in order.tolist():
                take = min(diff, int(f[idx].item()) - 1)
                f[idx] -= take
                diff -= take
                if diff <= 0:
                    break
        elif diff < 0:
            order = torch.argsort(f, descending=True)
            f[order[0]] += (-diff)
        assert int(f.sum().item()) == TOTAL
        cum = [0]
        for v in f.tolist():
            cum.append(cum[-1] + v)
        freqs.append(f)
        cums.append(cum)
    log_fn(f"tables delta={delta:g} tokens={Q.shape[0]} elapsed={time.time()-t0:.1f}s "
           f"nbins_range=[{int((hi-lo+1).min())},{int((hi-lo+1).max())}]")
    return dict(lo=lo.tolist(), hi=hi.tolist(), freqs=freqs, cums=cums)


def encode_item(q, table):
    """q: [256,d] int tensor; returns bytes."""
    lo = table["lo"]; hi = table["hi"]; cums = table["cums"]
    ql = q.tolist()
    ntok = len(ql); d = len(lo)
    enc = ArithmeticEncoder()
    for t in range(ntok):
        row = ql[t]
        for j in range(d):
            v = row[j]
            if v < lo[j]:
                v = lo[j]
            elif v > hi[j]:
                v = hi[j]
            idx = v - lo[j]
            enc.encode(cums[j][idx], cums[j][idx + 1], TOTAL)
    return enc.finish()


def decode_item(data, ntok, d, table):
    lo = table["lo"]; hi = table["hi"]; cums = table["cums"]; freqs = table["freqs"]
    dec = ArithmeticDecoder(data)
    out = []
    for t in range(ntok):
        row = []
        for j in range(d):
            idx = dec.decode(cums[j], TOTAL)
            row.append(lo[j] + idx)
        out.append(row)
    return torch.tensor(out, dtype=torch.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="scalar_bs_v1")
    p.add_argument("--qada_ckpt", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/qada_29100_step10000.pt")
    p.add_argument("--artifact", default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--vq_dim", type=int, default=64)
    p.add_argument("--deltas", default="0.8,1.2,1.6")
    p.add_argument("--p_values", default="0.0625,0.125,0.25,0.5,1.0")
    p.add_argument("--eval_items", type=int, default=64)
    p.add_argument("--table_items", type=int, default=1024)
    p.add_argument("--roundtrip_items", type=int, default=2)
    args = p.parse_args()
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
    cache_dir = out_root / "ar" / "cache"
    tpath = cache_dir / cache_key(args, train_files, "train")
    vpath = cache_dir / cache_key(args, val_files, "val")
    t0 = time.time()
    log(f"loading train cache: {tpath}")
    train_items = torch.load(tpath, map_location="cpu", weights_only=False)["items"]
    log(f"train cache loaded: {len(train_items)} items in {time.time()-t0:.1f}s")
    val_items = torch.load(vpath, map_location="cpu", weights_only=False)["items"][:args.eval_items]
    base_lp = [float(it["baseline_metrics"]["lpips"]) for it in val_items if it.get("baseline_metrics")]
    base_di = [float(it["baseline_metrics"]["dists"]) for it in val_items if it.get("baseline_metrics")]
    bpps = [float(it.get("baseline_bpp")) for it in val_items if it.get("baseline_bpp") is not None]
    log(f"baseline lpips={np.mean(base_lp):.5f} dists={np.mean(base_di):.5f} bpp={np.mean(bpps):.6f}")
    dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

    old_flash = ga_module._HAS_FLASH_ATTN
    ga_module._HAS_FLASH_ATTN = False
    decoder = model.decoder; decoder.float()
    qckpt = torch.load(args.qada_ckpt, map_location="cpu")
    decoder.load_state_dict(qckpt["decoder_state_dict"], strict=True)
    ca = qckpt.get("args", {}) if isinstance(qckpt.get("args", {}), dict) else {}
    adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                          hidden=int(ca.get("adapter_hidden", 2048)),
                          grid=decoder.grid_size,
                          use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
    adapter.load_state_dict(qckpt["adapter_state_dict"], strict=True)
    adapter.eval()
    for q in adapter.parameters(): q.requires_grad_(False)
    log(f"loaded QADA decoder+adapter from {args.qada_ckpt} step={qckpt.get('step','?')}")

    art = torch.load(args.artifact, map_location="cpu", weights_only=False)
    mu = art["mu"].to(args.device).float()
    V = art["V"].to(args.device).float()
    evals = art["evals"].to(args.device).float()
    stds_full = evals.clamp_min(1e-12).sqrt()
    d = min(args.vq_dim, V.shape[1])
    Vd = V[:, :d].contiguous(); st = stds_full[:d].contiguous()
    deltas = [float(v) for v in args.deltas.split(",")]
    pvals = [float(v) for v in args.p_values.split(",")]
    grid = decoder.grid_size; n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype

    g_tab = torch.Generator(device="cpu").manual_seed(args.seed + 99)
    tab_idx = torch.randperm(len(train_items), generator=g_tab)[:min(args.table_items, len(train_items))].tolist()
    table_items = [train_items[i] for i in tab_idx]
    tables = {}
    for delta in deltas:
        tables[str(delta)] = build_tables(adapter, table_items, mu, Vd, st, delta,
                                         args.table_items, args.device, log)
    # save tables (not counting as side info: shared encoder/decoder model tables)
    tab_path = out_root / "ar" / f"scalar_entropy_tables_{args.tag}.pt"
    torch.save({"tables": {k: {"lo": v["lo"], "hi": v["hi"], "freqs": [f.tolist() for f in v["freqs"]]}
                           for k, v in tables.items()},
                "meta": dict(vq_dim=d, deltas=deltas, table_items=args.table_items,
                             artifact=args.artifact, qada_ckpt=args.qada_ckpt)},
               tab_path)
    log(f"saved tables {tab_path} ({tab_path.stat().st_size/1e6:.2f}MB)")

    with torch.no_grad():
        xs = [adapter(it["enc_tokens"].to(args.device, dtype=torch.float32)).float()
              for it in val_items]
        zs = [((x - mu) @ Vd) / st for x in xs]

    results = []
    for delta in deltas:
        tab = tables[str(delta)]
        # encode/decode all eval items for exact bits; roundtrip first K items
        bits_items = []
        q_items = []
        for i, z in enumerate(zs):
            q = quantize_z(z, delta).cpu()  # [1,256,d]? z shape [1,256,d] maybe
            q2 = q.reshape(n_slots, d)
            data = encode_item(q2, tab)
            if i < args.roundtrip_items:
                dec = decode_item(data, n_slots, d, tab)
                ok = bool(torch.equal(dec, q2.to(torch.int32)))
                if not ok:
                    raise RuntimeError(f"roundtrip mismatch delta={delta} item={i}")
            bits_items.append(len(data) * 8)
            q_items.append(q2)
        bits_tok_mean = float(np.mean(bits_items)) / n_slots
        log(f"BS delta={delta:g} roundtrip_ok={args.roundtrip_items} "
            f"bits/item_mean={np.mean(bits_items):.1f} bits_tok_actual={bits_tok_mean:.2f}")

        recs = []
        trels = []
        with torch.no_grad():
            for x, q in zip(xs, q_items):
                xr = (((q.to(args.device).float() * delta) * st) @ Vd.T) + mu
                recs.append(xr)
                trels.append(float(((x - xr) ** 2).mean().item() /
                                   (x.reshape(-1, x.shape[-1]).var(dim=0).mean().item() + 1e-12)))
        tok_rel = float(np.mean(trels))
        for pval in pvals:
            lp_rows = []
            bits_frames = []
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
                    lp_rows.append(dict(lpips=m["lpips"], dists=m["dists"]))
                    n_tok = int(round(pval * n_slots))
                    # proportional bits for selected tokens + 2-bit delta header per frame
                    bits_frames.append(bits_items[i] / n_slots * n_tok + 2.0)
            extra_bpp = float(np.mean(bits_frames)) / (1280.0 * 720.0)
            total_bpp = float(np.mean(bpps)) + extra_bpp
            row = dict(delta=delta, p=pval, tok_rel=tok_rel,
                       bits_tok_actual=bits_tok_mean,
                       bits_frame=float(np.mean(bits_frames)),
                       extra_bpp_720p=extra_bpp, total_bpp=total_bpp,
                       baseline_bpp=float(np.mean(bpps)),
                       lpips=float(np.mean([r["lpips"] for r in lp_rows])),
                       dists=float(np.mean([r["dists"] for r in lp_rows])),
                       baseline_lpips=float(np.mean(base_lp)),
                       baseline_dists=float(np.mean(base_di)))
            results.append(row)
            log(f"BSRES delta={delta:g} p={pval:.4f} lpips={row['lpips']:.5f} "
                f"dists={row['dists']:.5f} bits_tok={bits_tok_mean:.1f} "
                f"bits_frame={row['bits_frame']:.0f} extra_bpp720={extra_bpp:.6f} "
                f"total_bpp={total_bpp:.6f}")
    out_path = out_root / "results" / f"ar_scalar_bs_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), baseline_lpips=float(np.mean(base_lp)),
                       baseline_dists=float(np.mean(base_di)),
                       baseline_bpp=float(np.mean(bpps)), results=results),
                  f, indent=2, ensure_ascii=False, default=str)
    log(f"saved {out_path}")
    ga_module._HAS_FLASH_ATTN = old_flash
    log("SCALAR BITSTREAM DONE")


if __name__ == "__main__":
    main()
