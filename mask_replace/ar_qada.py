#!/usr/bin/env python3
"""Quantization-aware decoder adaptation (QADA) on fixed train PCA+scalar quant tokens.

Frozen ft2 adapter + fixed train-PCA basis; train decoder on quantized tokens at
multiple scalar-quantization steps (delta) and partial replacement fractions p,
starting from proven ft2_289930_step100000 decoder. No codebook/P-Q bottleneck.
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
    DEFAULT_CKPT, DEFAULT_OUT, log, Recorder, compute_metrics, opt_loss,
    decode_with_mask_transform, make_selection,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder,
)
from mask_replace.ar_cache import load_or_build_items
from mask_replace.finetune_big import build_items_from_files


def empirical_bits_per_token(xs, mu, Vd, st, delta):
    bits = 0.0
    qs = []
    with torch.no_grad():
        for x in xs:
            z = ((x - mu) @ Vd) / st
            qs.append(torch.round(z / delta).to(torch.int32).cpu())
        d = Vd.shape[1]
        for j in range(d):
            vals = torch.cat([q[:, :, j].reshape(-1) for q in qs], dim=0)
            uniq, cnt = torch.unique(vals, return_counts=True)
            pr = cnt.float() / cnt.sum()
            bits += float(-(pr * pr.log2()).sum().item())
    return bits


def quantize_x(x, mu, Vd, st, delta):
    z = ((x - mu) @ Vd) / st
    zq = torch.round(z / delta) * delta
    return (zq * st) @ Vd.T + mu


def eval_qada(args, model, metric, decoder, adapter, mu, Vd, st,
              val_items, rec, probe_name, deltas, p_values, bits_map, max_items=64):
    if not val_items:
        return []
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = val_items[:max_items]
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            enc = item["enc_tokens"].to(device=device, dtype=torch.float32)
            x_tok = adapter(enc).float()
            xt_flat = x_tok.reshape(-1, x_tok.shape[-1])
            tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
            base = item.get("baseline_metrics", None)
            # p = 0 once
            pred, _ = decode_with_mask_transform(model, item_dec, device, None)
            m = compute_metrics(metric, item["target"], pred)
            row = dict(probe=probe_name, variant="qada", delta=0.0, p=0.0, item=i,
                       lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                       msssim=m["msssim"], tok_rel=0.0, bits_tok=0.0,
                       extra_bpp_720p=0.0)
            if base is not None:
                row.update(lpips_before=base["lpips"], dists_before=base["dists"])
            rec.add(**row); rows.append(row)
            for delta in deltas:
                xr = quantize_x(x_tok, mu, Vd, st, delta)
                trel = float(((x_tok - xr) ** 2).mean().item() / tok_var)
                repl = (xr + pos.unsqueeze(0)).to(dtype=dec_dtype)
                for pval in p_values:
                    if pval <= 0.0:
                        continue
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(device)
                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1),
                                           repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    n_tok = int(round(pval * n_slots))
                    btok = float(bits_map.get(str(delta), 0.0))
                    extra_bpp = btok * n_tok / (1280.0 * 720.0)
                    row = dict(probe=probe_name, variant="qada", delta=float(delta),
                               p=float(pval), item=i, lpips=m["lpips"], dists=m["dists"],
                               psnr=m["psnr"], msssim=m["msssim"], tok_rel=trel,
                               bits_tok=btok, extra_bpp_720p=extra_bpp)
                    if base is not None:
                        row.update(lpips_before=base["lpips"], dists_before=base["dists"])
                    rec.add(**row); rows.append(row)
    for delta in [0.0] + [float(d) for d in deltas]:
        for pval in [0.0] + [float(p) for p in p_values if float(p) > 0]:
            sub = [r for r in rows if r["delta"] == delta and abs(r["p"] - pval) < 1e-9]
            if not sub:
                continue
            log(f"{probe_name} qada delta={delta:g} p={pval:.4f} n={len(sub)} "
                f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                f"dists={np.mean([r['dists'] for r in sub]):.5f} "
                f"tok_rel={np.mean([r.get('tok_rel', 0) for r in sub]):.4f} "
                f"bits_tok={np.mean([r.get('bits_tok', 0) for r in sub]):.1f} "
                f"extra_bpp720={np.mean([r.get('extra_bpp_720p', 0) for r in sub]):.5f}")
    return rows


def aggregate_rows(rows):
    out = []
    keys = sorted(set((r["probe"], r["delta"], r["item"], r["p"]) for r in rows))
    for probe, delta, item, pval in keys:
        sub = [r for r in rows if r["probe"] == probe and r["delta"] == delta
               and r["item"] == item and r["p"] == pval]
        out.append(dict(probe=probe, variant="qada", delta=delta, item=item, p=pval,
                        n=len(sub),
                        lpips=float(np.mean([r["lpips"] for r in sub])),
                        dists=float(np.mean([r["dists"] for r in sub])),
                        psnr=float(np.mean([r["psnr"] for r in sub])),
                        msssim=float(np.mean([r["msssim"] for r in sub])),
                        tok_rel=float(np.mean([r.get("tok_rel", 0) for r in sub])),
                        bits_tok=float(np.mean([r.get("bits_tok", 0) for r in sub])),
                        extra_bpp_720p=float(np.mean([r.get("extra_bpp_720p", 0) for r in sub]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="qada_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--artifact",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--vq_dim", type=int, default=64)
    p.add_argument("--deltas", default="0.4,0.8,1.2,1.6")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr_decoder", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--p_zero_prob", type=float, default=0.15)
    p.add_argument("--p_one_prob", type=float, default=0.15)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--val_eval_items", type=int, default=64)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    p.add_argument("--use_cache", type=int, default=1)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    for sub in ("results", "logs", "ar"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for q in model.parameters(): q.requires_grad_(False)
    metric = VideoMetric_test().to(args.device).eval()
    for q in metric.parameters(): q.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "ar_qada", args.tag)
    all_eval_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                          metric, rec, build_items_from_files)
        val_items = (load_or_build_items(args, val_files, "val", model, dlf,
                                         metric, rec, build_items_from_files)
                     if val_files else [])
        dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

        art = torch.load(args.artifact, map_location="cpu", weights_only=False)
        mu = art["mu"].to(args.device).float()
        V = art["V"].to(args.device).float()
        evals = art["evals"].to(args.device).float()
        stds_full = evals.clamp_min(1e-12).sqrt()
        d = min(int(args.vq_dim), V.shape[1])
        Vd = V[:, :d].contiguous()
        st = stds_full[:d].contiguous()
        log(f"PCA artifact: {args.artifact} d={d} V={tuple(V.shape)}")

        decoder = model.decoder
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        decoder.float()
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
        adapter = MaskAdapter(
            in_dim=768, out_dim=decoder.width,
            hidden=int(ca.get("adapter_hidden", 2048)),
            grid=decoder.grid_size,
            use_conv=bool(ca.get("adapter_conv", 1)),
        ).to(args.device).float()
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        for q in adapter.parameters(): q.requires_grad_(False)
        adapter.eval()
        log(f"loaded decoder+adapter from {args.init_ckpt} step={ckpt.get('step', '?')}")
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        deltas = [float(v) for v in args.deltas.split(",")]
        # empirical marginal bits estimated on train sample (no val leakage)
        if train_items:
            g_bit = torch.Generator(device="cpu").manual_seed(args.seed + 2026)
            idxs = torch.randperm(len(train_items), generator=g_bit)[:min(64, len(train_items))].tolist()
            bit_items = [train_items[i] for i in idxs]
        else:
            bit_items = val_items[:64]
        bits_map = {}
        with torch.no_grad():
            xs_b = [adapter(it["enc_tokens"].to(args.device, dtype=torch.float32)).float()
                    for it in bit_items]
        for delta in deltas:
            btok = empirical_bits_per_token(xs_b, mu, Vd, st, delta)
            bits_map[str(delta)] = btok
            log(f"bits_map delta={delta:g} bits_tok_marginal={btok:.1f}")

        decoder.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": decoder.parameters(), "lr": args.lr_decoder}],
                                weight_decay=args.weight_decay)

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        milestones = sorted(set([max(1, args.steps // 4),
                                 max(1, args.steps // 2), args.steps]))
        log(f"qada train start steps={args.steps} milestones={milestones} "
            f"N_train={len(train_items)} N_val={len(val_items)} deltas={deltas}")

        loss_hist = []
        t0 = time.time()
        grid = decoder.grid_size
        n_slots = grid * grid
        pos_live = decoder.positional_embedding[1:1 + n_slots]
        for step in range(1, args.steps + 1):
            it = random.choice(train_items)
            enc = it["enc_tokens"].to(args.device, dtype=torch.float32)
            with torch.no_grad():
                x_tok = adapter(enc).float()
                delta = random.choice(deltas)
                xr = quantize_x(x_tok, mu, Vd, st, delta)
                tok_mse = float(((x_tok - xr) ** 2).mean().item())
                xt_flat = x_tok.reshape(-1, x_tok.shape[-1])
                tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
                # sample replacement fraction
                r = random.random()
                if r < args.p_zero_prob:
                    pval = 0.0
                elif r < args.p_zero_prob + args.p_one_prob:
                    pval = 1.0
                else:
                    pval = random.random()
                k_rep = int(round(pval * n_slots))
                if k_rep <= 0:
                    sel_cpu = torch.zeros(n_slots, dtype=torch.bool)
                elif k_rep >= n_slots:
                    sel_cpu = torch.ones(n_slots, dtype=torch.bool)
                else:
                    g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + step * 7 + 13)
                    sel_cpu = torch.zeros(n_slots, dtype=torch.bool)
                    sel_cpu[torch.randperm(n_slots, generator=g)[:k_rep]] = True
            sel = sel_cpu.to(args.device).unsqueeze(-1)
            repl = (xr + pos_live.unsqueeze(0)).to(dtype=torch.float32)
            z = it["z"].to(args.device).float()
            cond = {k: (v.to(args.device).float() if torch.is_tensor(v) else v)
                    for k, v in it["cond"].items()}
            ltf = it["long_term_feature"]
            ltf = ltf.to(args.device).float() if torch.is_tensor(ltf) else None

            def pre_hook(mod, xargs, sel=sel, repl=repl):
                x = xargs[0]
                mask_in = x[:, 1:1 + n_slots]
                new_mask = torch.where(sel, repl.to(dtype=mask_in.dtype), mask_in)
                return (torch.cat([x[:, :1], new_mask, x[:, 1 + n_slots:]], dim=1),)

            handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
            try:
                pred, _ = decoder(z, cond, fa_idx=it["fa_idx"],
                                  long_term_feature=ltf, stack_shape=it["stack_shape"])
            finally:
                handle.remove()
            loss = opt_loss(metric, it["target"], pred, "lpips_dists")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0).item())
            opt.step()
            sched.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                log(f"qada step {step}/{args.steps} loss={lv:.4f} avg={recent:.4f} "
                    f"delta={delta:g} p={pval:.3f} tok_rel={tok_mse/tok_var:.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} gd={gn:.2f} mem={mem:.2f}G "
                    f"elapsed={time.time()-t0:.1f}s")
                rec.add(probe="qada_step", step=step, loss=lv, loss_avg=recent,
                        delta=delta, p=pval, tok_rel=tok_mse / tok_var,
                        lr=opt.param_groups[0]["lr"], grad=gn, mem_gb=mem,
                        elapsed_s=time.time() - t0)
            if step in milestones:
                if args.eval_at_milestones and val_items:
                    rows = eval_qada(args, model, metric, decoder, adapter, mu, Vd, st,
                                     val_items, rec, f"qada_val_step{step}", deltas,
                                     [float(v) for v in args.eval_p if float(v) > 0],
                                     bits_map, max_items=args.val_eval_items)
                    all_eval_rows.extend(rows)
                    decoder.train()
                ckpt_path = out_root / "ar" / f"qada_{args.tag}_step{step}.pt"
                torch.save(dict(
                    step=step,
                    decoder_state_dict={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                    adapter_state_dict={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                    args=vars(args), artifact=args.artifact,
                    pca_mu=mu.cpu(), pca_V=V.cpu(), pca_evals=evals.cpu(),
                    deltas=deltas, bits_map=bits_map,
                ), ckpt_path)
                log(f"qada milestone ckpt saved {ckpt_path}")
                rec.add(probe="milestone_ckpt", step=step, path=str(ckpt_path))

        sp = out_root / "results" / f"ar_qada_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), bits_map=bits_map,
                           eval_rows=aggregate_rows(all_eval_rows)),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("AR QADA TRAIN DONE")


if __name__ == "__main__":
    main()
