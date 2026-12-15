#!/usr/bin/env python3
"""Follow-up probes: training-free mask optimization vs mask<-image-token injection.

Subset default: HEVC-B clips 0,4, P-frames 1-4, qps 0,7 (16 frame observations).
Probes:
  p1_tf_global : per-frame global mask delta, cosine-lr, more steps (better converged)
  p1_tf_block  : per-frame per-spatial-block mask delta [N,1,D] (larger tf capacity)
  p2_additive  : norm-matched encoder-token residual injected additively:
                 mask_in + g * (proj_norm(enc) - mask_token), sweep g
  p3_cond_slot : put decoder-native target tokens into decoder cond_x slots
                 (keeping learned mask), sweep replacement fraction
  p4_adapter   : reconstruction-trained linear residual adapter W(768->1024)
                 from encoder hidden tokens, additive into mask slots;
                 train frames 1-2, eval held-out frames 3-4 (per clip/qp oracle)

All are oracle/diagnostic (GT used for optimization/evaluation; no bitstream cost).
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.dlf.src.models.codec_sq_fixbpp import Codec
from evaluator import VideoMetric_test
from data.test_dataset_resize import test_dataset_resize

from mask_replace.run import (
    DATASETS, INDEX_MAP, RATE_GOP_SIZE, RESET_INTERVAL,
    DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, decode_with_mask_transform,
    decoder_target_content, fit_ridge, run_baseline_clip_qp,
    make_selection,
)


def eval_mask(model, metric, item, device, tf):
    with torch.no_grad():
        pred, _ = decode_with_mask_transform(model, item, device, tf)
        return compute_metrics(metric, item["target"], pred)


def optimize_delta_probe(model, metric, item, device, mode, steps, lr, loss_type):
    """Per-frame delta optimization, mode='global' shape [1,1,D] or 'block' [N,1,D]."""
    decoder = model.decoder
    grid = decoder.grid_size
    D = decoder.width
    N = item["z"].shape[0]
    shape = (1, 1, D) if mode == "global" else (N, 1, D)
    delta = torch.zeros(*shape, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    best_loss = float("inf")
    best_delta = delta.detach().clone()
    best_step = -1
    trace = []
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pred, _ = decode_with_mask_transform(
            model, item, device,
            lambda mask_in, d=delta: mask_in + d.to(mask_in.dtype),
        )
        loss = opt_loss(metric, item["target"], pred, loss_type)
        loss.backward()
        step_loss = float(loss.detach().item())
        trace.append(step_loss)
        if step_loss < best_loss:
            best_loss = step_loss
            best_delta = delta.detach().clone()
            best_step = step
        opt.step()
        sched.step()
    delta = best_delta
    # evaluate best delta
    m = eval_mask(model, metric, item, device,
                  lambda mask_in, d=delta: mask_in + d.to(mask_in.dtype))
    if mode == "global":
        dnorm = float(delta.norm().item())
        dnorm_per_block = None
    else:
        dnorm = float(delta.norm().item())
        dnorm_per_block = float(delta.reshape(N, -1).norm(dim=-1).mean().item())
    return dict(
        metrics=m,
        delta_norm=dnorm,
        delta_norm_per_block=dnorm_per_block,
        best_loss=best_loss,
        best_step=best_step,
        elapsed_s=time.time() - t0,
        trace_first=trace[0] if trace else None,
        trace_last=trace[-1] if trace else None,
    )


def state_p2_additive(args, model, metric, items, clip, qp, rec):
    """Sweep additive gate g on norm-matched encoder-token residual in mask slots."""
    grid = model.decoder.grid_size
    decoder = model.decoder
    dtype = decoder.mask_token.dtype
    device = args.device
    N = next(iter(items.values()))["z"].shape[0]
    pos_mask = decoder.positional_embedding[1:1 + grid * grid].detach().to(device=device, dtype=dtype)
    frames_sorted = sorted(items)
    enc_list = [items[f]["enc_tokens"].to(device) for f in frames_sorted]
    tgt_list = [decoder_target_content(model, items[f]["target"], items[f]["stack_shape"], device)
                for f in frames_sorted]
    ridge = fit_ridge(enc_list, tgt_list, lam=args.ridge_lam,
                      max_tokens=args.ridge_max_tokens, seed=args.seed, device=device)
    log(f"p2 ridge clip={clip} qp={qp} r2={ridge['fit_r2']:.4f}")
    mask_tok = decoder.mask_token.detach().to(device=device, dtype=dtype)  # [1,1,D]
    mask_norm = float(mask_tok.float().norm().item())
    g_values = args.g_values
    for f in frames_sorted:
        item = items[f]
        proj = apply_ridge_to_device(ridge, items[f]["enc_tokens"], device).float()  # [N,256,D]
        proj_norm = proj * (mask_norm / proj.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        r_cont = (proj_norm.to(dtype) - mask_tok).to(dtype)  # broadcast mask_tok
        base = item["baseline_metrics"]
        rec.add(probe="p2_additive", clip=clip, qp=qp, frame=f, g=0.0,
                lpips=base["lpips"], dists=base["dists"], psnr=base["psnr"],
                msssim=base["msssim"], bpp=item["baseline_bpp"])
        for g in g_values:
            if g == 0.0:
                continue
            def tf(mask_in, g=g, r_cont=r_cont):
                return mask_in + g * r_cont.to(dtype=mask_in.dtype)
            m = eval_mask(model, metric, item, device, tf)
            rec.add(probe="p2_additive", clip=clip, qp=qp, frame=f, g=float(g),
                    lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                    msssim=m["msssim"], delta_lpips=m["lpips"] - base["lpips"],
                    delta_dists=m["dists"] - base["dists"], bpp=item["baseline_bpp"])
    return dict(ridge_r2=ridge["fit_r2"], g_values=g_values)


def apply_ridge_to_device(ridge, enc_tokens_cpu, device):
    X = enc_tokens_cpu.reshape(-1, enc_tokens_cpu.shape[-1]).float()
    Xn = (X - ridge["mx"]) / ridge["sx"]
    Y = Xn @ ridge["W"] + ridge["my"]
    return Y.reshape(*enc_tokens_cpu.shape[:-1], Y.shape[-1]).to(device)


def state_p3_cond_slot(args, model, metric, items, clip, qp, rec):
    """Put decoder-native target patch tokens into decoder cond_x slots,
    keeping learned mask tokens untouched. Sweep replacement fraction."""
    grid = model.decoder.grid_size
    decoder = model.decoder
    dtype = decoder.mask_token.dtype
    device = args.device
    N = next(iter(items.values()))["z"].shape[0]
    frames_sorted = sorted(items)
    cond_pos = decoder.cond_positional_embedding.detach().to(device=device, dtype=dtype)
    # decoder seq layout: [cls+mask(1+256)] + [latent(32)] + [cond_x(256) + memory(32)]
    cond_start = 1 + grid * grid + decoder.num_latent_tokens
    cond_len = grid * grid
    for f in frames_sorted:
        item = items[f]
        base = item["baseline_metrics"]
        tgt = decoder_target_content(model, item["target"], item["stack_shape"], device)  # [N,256,D]
        repl = (tgt + cond_pos.unsqueeze(0)).to(dtype)  # [N,256,D]
        rec.add(probe="p3_cond_slot", clip=clip, qp=qp, frame=f, fraction=0.0,
                lpips=base["lpips"], dists=base["dists"], psnr=base["psnr"],
                msssim=base["msssim"], bpp=item["baseline_bpp"])
        for frac in args.cond_fractions:
            if frac <= 0:
                continue
            sel = make_selection(N, grid, frac, seed=args.seed + 2000 + f).to(device).unsqueeze(-1)
            handle = None
            def pre_hook(mod, xargs, sel=sel, repl=repl):
                x = xargs[0]
                cond_in = x[:, cond_start:cond_start + cond_len]
                new_cond = torch.where(sel, repl.to(dtype=cond_in.dtype), cond_in)
                new_x = torch.cat([
                    x[:, :cond_start], new_cond, x[:, cond_start + cond_len:],
                ], dim=1)
                return (new_x,)
            handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
            try:
                with torch.no_grad():
                    pred, _ = decoder(
                        item["z"].to(device), to_device_cond_local(item["cond"], device),
                        fa_idx=item["fa_idx"],
                        long_term_feature=(item["long_term_feature"].to(device)
                                           if torch.is_tensor(item["long_term_feature"]) else None),
                        stack_shape=item["stack_shape"],
                    )
                    m = compute_metrics(metric, item["target"], pred)
            finally:
                handle.remove()
            rec.add(probe="p3_cond_slot", clip=clip, qp=qp, frame=f, fraction=float(frac),
                    lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                    msssim=m["msssim"], delta_lpips=m["lpips"] - base["lpips"],
                    delta_dists=m["dists"] - base["dists"], bpp=item["baseline_bpp"])
    return dict(cond_fractions=args.cond_fractions)


def to_device_cond_local(cond, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cond.items()}


def state_p4_adapter(args, model, metric, items, clip, qp, rec):
    """Reconstruction-trained linear residual adapter from encoder hidden tokens
    into mask slots (additive to learned mask). Train frames 1-2, eval 3-4."""
    grid = model.decoder.grid_size
    decoder = model.decoder
    device = args.device
    frames = sorted(items)
    if len(frames) < 4:
        train_frames = frames[:max(1, len(frames) // 2)]
        eval_frames = frames[max(1, len(frames) // 2):] or frames
    else:
        train_frames = frames[:2]
        eval_frames = frames[2:4]
    W = torch.zeros(768, decoder.width, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W], lr=args.adapter_lr)
    best_loss = float("inf")
    best_W = W.detach().clone()
    best_step = -1
    trace = []
    t0 = time.time()
    log(f"p4 adapter clip={clip} qp={qp} train={train_frames} eval={eval_frames} lr={args.adapter_lr} steps={args.adapter_steps}")
    for step in range(args.adapter_steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for f in train_frames:
            item = items[f]
            enc = items[f]["enc_tokens"].to(device).float()
            enc_unit = enc / enc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            def tf(mask_in, enc_unit=enc_unit, W=W):
                res = enc_unit @ W
                return mask_in + res.to(dtype=mask_in.dtype)
            pred, _ = decode_with_mask_transform(model, item, device, tf)
            loss = opt_loss(metric, item["target"], pred, args.loss) / len(train_frames)
            loss.backward()
            total += float(loss.detach().item())
        trace.append(total)
        if total < best_loss:
            best_loss = total
            best_W = W.detach().clone()
            best_step = step
        opt.step()
        if step == 0 or (step + 1) % max(1, args.adapter_steps // 4) == 0 or step == args.adapter_steps - 1:
            log(f"p4 adapter clip={clip} qp={qp} step={step+1}/{args.adapter_steps} loss={total:.5f} best={best_loss:.5f}@{best_step} |W|={W.norm().item():.3f}")
    W_eval = best_W.to(device=device, dtype=torch.float32)
    res_stats = {}
    for f in frames:
        item = items[f]
        enc = items[f]["enc_tokens"].to(device).float()
        enc_unit = enc / enc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        with torch.no_grad():
            res = enc_unit @ W_eval
            rn = float(res.norm(dim=-1).mean().item())
            pred, _ = decode_with_mask_transform(
                model, item, device,
                lambda mask_in, res=res: mask_in + res.to(dtype=mask_in.dtype),
            )
            m = compute_metrics(metric, item["target"], pred)
        role = "train" if f in train_frames else "eval"
        base = item["baseline_metrics"]
        rec.add(probe="p4_adapter", clip=clip, qp=qp, frame=f, role=role,
                train_frames=train_frames, eval_frames=eval_frames,
                adapter_lr=args.adapter_lr, adapter_steps=args.adapter_steps,
                best_step=best_step, residual_norm_mean=rn,
                lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"], msssim=m["msssim"],
                lpips_before=base["lpips"], dists_before=base["dists"],
                psnr_before=base["psnr"], msssim_before=base["msssim"],
                delta_lpips=m["lpips"] - base["lpips"],
                delta_dists=m["dists"] - base["dists"],
                bpp=item["baseline_bpp"],
                elapsed_s=time.time() - t0,
                trace_first=trace[0] if trace else None,
                trace_last=trace[-1] if trace else None)
        res_stats[f] = rn
    return dict(train_frames=train_frames, eval_frames=eval_frames,
                best_step=best_step, best_loss=best_loss, residual_norm=res_stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probes", nargs="+", default=["p1_tf_global"],
                   choices=["p1_tf_global", "p1_tf_block", "p2_additive", "p3_cond_slot", "p4_adapter"])
    p.add_argument("--dataset", default="HEVC_B", choices=list(DATASETS.keys()))
    p.add_argument("--data_root", default=None)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--clips", nargs="+", default=["0", "4"])
    p.add_argument("--frames", nargs="+", default=["1-4"])
    p.add_argument("--qps", nargs="+", type=int, default=[0, 7])
    p.add_argument("--tag", default="probe_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--tf_steps", type=int, default=50)
    p.add_argument("--tf_block_steps", type=int, default=40)
    p.add_argument("--tf_lr", type=float, default=0.001)
    p.add_argument("--g_values", nargs="+", type=float,
                   default=[-1.0, -0.5, -0.25, -0.1, 0.05, 0.1, 0.25, 0.5, 1.0])
    p.add_argument("--cond_fractions", nargs="+", type=float,
                   default=[0.0625, 0.25, 1.0])
    p.add_argument("--adapter_lr", type=float, default=1e-4)
    p.add_argument("--adapter_steps", type=int, default=20)
    p.add_argument("--ridge_lam", type=float, default=1.0)
    p.add_argument("--ridge_max_tokens", type=int, default=16384)
    args = p.parse_args()

    args.clips = parse_int_list(args.clips)
    args.frames = parse_int_list(args.frames)
    if isinstance(args.qps, int):
        args.qps = [args.qps]
    args.probes = list(dict.fromkeys(args.probes))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    log(f"args: {vars(args)}")
    log(f"torch={torch.__version__} cuda={torch.version.cuda} device={args.device} "
        f"gpu={torch.cuda.get_device_name(args.gpu)}")

    dcfg = DATASETS[args.dataset]
    data_root = args.data_root or dcfg["base"]
    ckpt_root = Path(args.ckpt_root)
    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    args.scale_area = 1.0

    max_frame = max(args.frames)
    ds = test_dataset_resize(data_root, patch_h=dcfg["patch_h"], patch_w=dcfg["patch_w"],
                             frame_num=max_frame + 1)
    clips = [c for c in args.clips if c < len(ds.seqs)]
    frames_by_clip = {}
    clip_names = {}
    for c in clips:
        frames_by_clip[c] = ds[c]
        clip_names[c] = str(ds.seqs[c].get("path", c)).split("/")[-1]
        log(f"loaded clip[{c}]={clip_names[c]} shape={tuple(frames_by_clip[c].shape)}")

    cfg = OmegaConf.load(ckpt_root / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(ckpt_root / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    log("GVC1D loaded")

    I_cfg = OmegaConf.load(ROOT / "modeling" / "dlf" / "codec_sq_fixbpp_for_test.yaml")
    I_codec = Codec(**I_cfg.model.params)
    sd = torch.load(str(ckpt_root / "I_frame" / "DLF.ckpt"), map_location="cpu")["state_dict"]
    sd = {k: v for k, v in sd.items()
          if not (k.startswith("img_loss") or k.startswith("loss.perceptual_loss"))}
    sd = {k: v for k, v in sd.items() if k not in ["epoch_for_strategy", "lmbda_idx", "lmbda_list"]}
    I_codec.load_state_dict(sd, strict=True)
    I_codec = I_codec.to(args.device).eval()
    for p_ in I_codec.parameters():
        p_.requires_grad_(False)
    iframe_cache = {}
    for c in clips:
        ref = frames_by_clip[c][0].unsqueeze(0).float().to(args.device)
        with torch.no_grad():
            enc, bpp_i = I_codec.forward_one_frame(ref, return_bpp=True)
        iframe_cache[c] = (enc.detach().cpu().float().clone(), float(torch.as_tensor(bpp_i).mean().item()))
        log(f"I-frame clip={clip_names[c]} bpp_i={iframe_cache[c][1]:.6f}")
    del I_codec
    torch.cuda.empty_cache()

    metric = VideoMetric_test().to(args.device).eval()
    for p_ in metric.parameters():
        p_.requires_grad_(False)
    log("metric loaded")

    rec = Recorder(out_root, "probe", args.tag)
    summaries = {}
    try:
        for c in clips:
            cname = clip_names[c]
            for qp in args.qps:
                log(f"=== probe clip[{c}]={cname} qp={qp} start ===")
                args._clip_name = cname
                args.qp = qp
                items = run_baseline_clip_qp(
                    model, args, frames_by_clip[c], iframe_cache[c][0],
                    args.frames, args.device, metric, capture_enc_tokens=True,
                )
                # baseline records for selected frames
                for f in sorted(items):
                    base = items[f]["baseline_metrics"]
                    rec.add(probe="baseline", clip=cname, qp=qp, frame=f,
                            lpips=base["lpips"], dists=base["dists"], psnr=base["psnr"],
                            msssim=base["msssim"], bpp=items[f]["baseline_bpp"])
                if "p1_tf_global" in args.probes:
                    for f in sorted(items):
                        r = optimize_delta_probe(model, metric, items[f], args.device,
                                                 "global", args.tf_steps, args.tf_lr, args.loss)
                        base = items[f]["baseline_metrics"]
                        rec.add(probe="p1_tf_global", clip=cname, qp=qp, frame=f,
                                steps=args.tf_steps, lr=args.tf_lr, **r["metrics"],
                                lpips_before=base["lpips"], dists_before=base["dists"],
                                delta_lpips=r["metrics"]["lpips"] - base["lpips"],
                                delta_dists=r["metrics"]["dists"] - base["dists"],
                                delta_norm=r["delta_norm"], best_loss=r["best_loss"],
                                best_step=r["best_step"], elapsed_s=r["elapsed_s"],
                                trace_first=r["trace_first"], trace_last=r["trace_last"],
                                bpp=items[f]["baseline_bpp"])
                        log(f"p1_global clip={cname} qp={qp} f={f} "
                            f"dLP={r['metrics']['lpips']-base['lpips']:.5f} "
                            f"dDI={r['metrics']['dists']-base['dists']:.5f} best@{r['best_step']}")
                if "p1_tf_block" in args.probes:
                    for f in sorted(items):
                        r = optimize_delta_probe(model, metric, items[f], args.device,
                                                 "block", args.tf_block_steps, args.tf_lr, args.loss)
                        base = items[f]["baseline_metrics"]
                        rec.add(probe="p1_tf_block", clip=cname, qp=qp, frame=f,
                                steps=args.tf_block_steps, lr=args.tf_lr, **r["metrics"],
                                lpips_before=base["lpips"], dists_before=base["dists"],
                                delta_lpips=r["metrics"]["lpips"] - base["lpips"],
                                delta_dists=r["metrics"]["dists"] - base["dists"],
                                delta_norm=r["delta_norm"],
                                delta_norm_per_block=r["delta_norm_per_block"],
                                best_loss=r["best_loss"], best_step=r["best_step"],
                                elapsed_s=r["elapsed_s"],
                                trace_first=r["trace_first"], trace_last=r["trace_last"],
                                bpp=items[f]["baseline_bpp"])
                        log(f"p1_block clip={cname} qp={qp} f={f} "
                            f"dLP={r['metrics']['lpips']-base['lpips']:.5f} "
                            f"dDI={r['metrics']['dists']-base['dists']:.5f} best@{r['best_step']}")
                if "p2_additive" in args.probes:
                    summaries["p2_additive"] = state_p2_additive(args, model, metric, items, cname, qp, rec)
                if "p3_cond_slot" in args.probes:
                    summaries["p3_cond_slot"] = state_p3_cond_slot(args, model, metric, items, cname, qp, rec)
                if "p4_adapter" in args.probes:
                    summaries["p4_adapter"] = state_p4_adapter(args, model, metric, items, cname, qp, rec)
                del items
                torch.cuda.empty_cache()
                log(f"=== probe clip[{c}]={cname} qp={qp} done ===")
    finally:
        rec.close()
    # write raw summary is jsonl; also simple summary metadata
    sp = out_root / "results" / f"probe_{args.tag}.meta.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(dict(tag=args.tag, args=vars(args), last_summaries=summaries), f,
                  indent=2, ensure_ascii=False, default=str)
    log(f"summary meta -> {sp}")
    log("PROBE ALL DONE")


if __name__ == "__main__":
    main()
