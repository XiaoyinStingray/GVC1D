#!/usr/bin/env python3
"""Mechanism exploration: mask-token residual from encoder target tokens (A).

Scope: oracle/diagnostic mechanism study (no bitstream/side-info cost accounting).
User priority: source A = encoder discarded target image patch hidden tokens.

Runs:
  broad additive sweep on HEVC-B 5 clips x P-frames 1-16 x qps {0,2,4,7}:
    - A residual: norm-matched encoder hidden token projection -> additive residual
      mask_in + g * (proj_norm(enc) - mask_token), sweep g
    - controls: random direction, shuffled spatial positions, wrong-frame residual
    - source B: decoder-native target tokens residual (for comparison)
  per-clip/qp reconstruction-trained linear residual adapter W(768->1024)
    additive into mask slots; train frames 1-2, eval held-out frames 3-4;
    SVD low-rank projection eval; scale diagnostic
  cross-clip adapter (leave-two-clips-out folds on {0,4}) to test generalization
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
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
    DATASETS, DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, decode_with_mask_transform,
    decoder_target_content, fit_ridge, run_baseline_clip_qp,
)
from mask_replace.probe import apply_ridge_to_device, eval_mask


def rand_like_norm(shape, ref, seed, device, dtype):
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(shape, generator=g, dtype=torch.float32)
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rn = ref.float().norm(dim=-1, keepdim=True).to(torch.float32)
    return (z * rn.cpu()).to(device=device, dtype=dtype)


def shuffle_positions(x, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    flat = x.reshape(-1, x.shape[-1])
    perm = torch.randperm(flat.shape[0], generator=g).to(x.device)
    return flat[perm].reshape_as(x)


def eval_transform(model, metric, item, device, tf):
    with torch.no_grad():
        pred, _ = decode_with_mask_transform(model, item, device, tf)
        return compute_metrics(metric, item["target"], pred)


def train_adapter(args, model, metric, items_train, items_eval, items_all_for_stats,
                  device, tag_info, fold_name):
    """Train linear residual adapter W: enc_unit @ W added to mask slots.
    Returns (W_cpu, best_loss, best_step, trace)."""
    decoder = model.decoder
    W = torch.zeros(768, decoder.width, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W], lr=args.adapter_lr)
    best_loss = float("inf")
    best_W = W.detach().clone()
    best_step = -1
    trace = []
    t0 = time.time()
    for step in range(args.adapter_steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for item in items_train:
            enc = item["enc_tokens"].to(device).float()
            enc_unit = enc / enc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            def tf(mask_in, eu=enc_unit, W=W):
                return mask_in + (eu @ W).to(dtype=mask_in.dtype)
            pred, _ = decode_with_mask_transform(model, item, device, tf)
            loss = opt_loss(metric, item["target"], pred, args.loss) / len(items_train)
            loss.backward()
            total += float(loss.detach().item())
        trace.append(total)
        if total < best_loss:
            best_loss = total
            best_W = W.detach().clone()
            best_step = step
        opt.step()
        if step == 0 or (step + 1) % max(1, args.adapter_steps // 5) == 0 or step == args.adapter_steps - 1:
            log(f"{fold_name} adapter step={step+1}/{args.adapter_steps} loss={total:.6f} "
                f"best={best_loss:.6f}@{best_step} |W|={W.norm().item():.4f}")
    return best_W.detach().cpu().float(), best_loss, best_step, trace, time.time() - t0


def evaluate_adapter(args, model, metric, W_cpu, items, role, probe, clip, qp,
                     rec, extra=None):
    device = args.device
    W = W_cpu.to(device=device, dtype=torch.float32)
    for item in items:
        enc = item["enc_tokens"].to(device).float()
        enc_unit = enc / enc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        with torch.no_grad():
            res = enc_unit @ W
            rn = float(res.norm(dim=-1).mean().item())
            pred, _ = decode_with_mask_transform(
                model, item, device,
                lambda mask_in, res=res: mask_in + res.to(dtype=mask_in.dtype),
            )
            m = compute_metrics(metric, item["target"], pred)
        base = item["baseline_metrics"]
        fields = dict(
            probe=probe, clip=clip, qp=qp, frame=item["frame_idx"], role=role,
            residual_norm_mean=rn,
            lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"], msssim=m["msssim"],
            lpips_before=base["lpips"], dists_before=base["dists"],
            psnr_before=base["psnr"], msssim_before=base["msssim"],
            delta_lpips=m["lpips"] - base["lpips"],
            delta_dists=m["dists"] - base["dists"],
            bpp=item["baseline_bpp"],
        )
        if extra:
            fields.update(extra)
        rec.add(**fields)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="HEVC_B", choices=list(DATASETS.keys()))
    p.add_argument("--data_root", default=None)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--clips", nargs="+", default=["0-4"])
    p.add_argument("--frames", nargs="+", default=["1-16"])
    p.add_argument("--qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--tag", default="explore_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--g_values", nargs="+", type=float,
                   default=[0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3])
    p.add_argument("--ctrl_g_values", nargs="+", type=float, default=[0.1, 0.25])
    p.add_argument("--b_g_values", nargs="+", type=float, default=[0.05, 0.1, 0.25])
    p.add_argument("--adapter_lr", type=float, default=2e-4)
    p.add_argument("--adapter_steps", type=int, default=40)
    p.add_argument("--cross_steps", type=int, default=30)
    p.add_argument("--cross_heldout", nargs="+", type=int, default=[0, 4])
    p.add_argument("--adapter_lowrank", nargs="+", type=int, default=[1, 4, 16, 64])
    p.add_argument("--adapter_scale_values", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    p.add_argument("--ridge_lam", type=float, default=1.0)
    p.add_argument("--ridge_max_tokens", type=int, default=16384)
    p.add_argument("--do_cross", type=int, default=1)
    args = p.parse_args()

    args.clips = parse_int_list(args.clips)
    args.frames = parse_int_list(args.frames)
    if isinstance(args.qps, int):
        args.qps = [args.qps]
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

    rec = Recorder(out_root, "explore", args.tag)
    cross_pool = {}  # (clip_idx, qp, frame_idx) -> item for frames 1-4 at qps 0,7 (cross adapter)
    cell_summaries = []
    try:
        for c in clips:
            cname = clip_names[c]
            for qp in args.qps:
                log(f"=== explore clip[{c}]={cname} qp={qp} start ===")
                args._clip_name = cname
                args.qp = qp
                items = run_baseline_clip_qp(
                    model, args, frames_by_clip[c], iframe_cache[c][0],
                    args.frames, args.device, metric, capture_enc_tokens=True,
                )
                frames_sorted = sorted(items)
                for f in frames_sorted:
                    base = items[f]["baseline_metrics"]
                    rec.add(probe="baseline", clip=cname, qp=qp, frame=f,
                            lpips=base["lpips"], dists=base["dists"], psnr=base["psnr"],
                            msssim=base["msssim"], bpp=items[f]["baseline_bpp"])

                decoder = model.decoder
                dtype = decoder.mask_token.dtype
                mask_tok = decoder.mask_token.detach().to(device=args.device, dtype=dtype)
                mask_norm = float(mask_tok.float().norm().item())

                # fit ridge A: encoder hidden -> decoder target tokens using all selected frames
                enc_list = [items[f]["enc_tokens"].to(args.device) for f in frames_sorted]
                tgt_list = [decoder_target_content(model, items[f]["target"],
                                                   items[f]["stack_shape"], args.device)
                            for f in frames_sorted]
                ridge = fit_ridge(enc_list, tgt_list, lam=args.ridge_lam,
                                  max_tokens=args.ridge_max_tokens, seed=args.seed,
                                  device=args.device)
                log(f"ridge clip={cname} qp={qp} r2={ridge['fit_r2']:.4f}")
                rec.add(probe="ridge_fit", clip=cname, qp=qp, fit_r2=ridge["fit_r2"],
                        fit_mse=ridge["fit_mse"])

                # precompute residuals A and B for each frame
                rA = {}
                rB = {}
                for f in frames_sorted:
                    proj = apply_ridge_to_device(ridge, items[f]["enc_tokens"], args.device).float()
                    proj_n = proj * (mask_norm / proj.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    rA[f] = (proj_n.to(dtype) - mask_tok).to(dtype)  # broadcast mask_tok [1,1,D]
                    tgt = decoder_target_content(model, items[f]["target"],
                                                 items[f]["stack_shape"], args.device).float()
                    tgt_n = tgt * (mask_norm / tgt.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    rB[f] = (tgt_n.to(dtype) - mask_tok).to(dtype)

                # broad additive sweep + controls on all frames selected
                for idx_f, f in enumerate(frames_sorted):
                    item = items[f]
                    base = item["baseline_metrics"]
                    # A g sweep
                    g_metrics = {}
                    for g in args.g_values:
                        tf = lambda mask_in, r=rA[f], g=g: mask_in + g * r.to(dtype=mask_in.dtype)
                        m = eval_transform(model, metric, item, args.device, tf)
                        g_metrics[g] = m
                        rec.add(probe="pA_additive", clip=cname, qp=qp, frame=f, g=float(g),
                                lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                                msssim=m["msssim"], delta_lpips=m["lpips"] - base["lpips"],
                                delta_dists=m["dists"] - base["dists"], bpp=item["baseline_bpp"])
                    best_g = min(g_metrics, key=lambda g: g_metrics[g]["lpips"] + g_metrics[g]["dists"])
                    best_lp_g = min(g_metrics, key=lambda g: g_metrics[g]["lpips"])
                    best_di_g = min(g_metrics, key=lambda g: g_metrics[g]["dists"])
                    rec.add(probe="pA_oracle_g", clip=cname, qp=qp, frame=f,
                            best_g_sum=float(best_g), best_g_lpips=float(best_lp_g),
                            best_g_dists=float(best_di_g),
                            lpips=g_metrics[best_g]["lpips"], dists=g_metrics[best_g]["dists"],
                            psnr=g_metrics[best_g]["psnr"], msssim=g_metrics[best_g]["msssim"],
                            delta_lpips=g_metrics[best_g]["lpips"] - base["lpips"],
                            delta_dists=g_metrics[best_g]["dists"] - base["dists"])
                    # controls: random direction, shuffled positions, wrong-frame A
                    seed_base = args.seed * 100003 + c * 1009 + qp * 37 + f
                    r_rand = rand_like_norm(rA[f].shape, rA[f], seed_base + 1, args.device, dtype)
                    r_shuf = shuffle_positions(rA[f], seed_base + 2)
                    r_wrong = rA[frames_sorted[(idx_f + max(1, len(frames_sorted) // 2)) % len(frames_sorted)]]
                    for ctrl_name, ctrl_r in [("random_dir", r_rand),
                                              ("shuffled_pos", r_shuf),
                                              ("wrong_frame", r_wrong)]:
                        for g in args.ctrl_g_values:
                            tf = lambda mask_in, r=ctrl_r, g=g: mask_in + g * r.to(dtype=mask_in.dtype)
                            m = eval_transform(model, metric, item, args.device, tf)
                            rec.add(probe="pA_control", clip=cname, qp=qp, frame=f,
                                    control=ctrl_name, g=float(g),
                                    lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                                    msssim=m["msssim"],
                                    delta_lpips=m["lpips"] - base["lpips"],
                                    delta_dists=m["dists"] - base["dists"],
                                    bpp=item["baseline_bpp"])
                    # B source comparison
                    for g in args.b_g_values:
                        tf = lambda mask_in, r=rB[f], g=g: mask_in + g * r.to(dtype=mask_in.dtype)
                        m = eval_transform(model, metric, item, args.device, tf)
                        rec.add(probe="pB_additive", clip=cname, qp=qp, frame=f, g=float(g),
                                lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                                msssim=m["msssim"], delta_lpips=m["lpips"] - base["lpips"],
                                delta_dists=m["dists"] - base["dists"], bpp=item["baseline_bpp"])

                # per-clip/qp adapter training (frames 1-2 train, 3-4 eval)
                aframes = [f for f in frames_sorted if f <= 4]
                if len(aframes) >= 4:
                    train_items = [items[1], items[2]]
                    eval_items = [items[3], items[4]]
                else:
                    mid = max(1, len(aframes) // 2)
                    train_items = [items[f] for f in aframes[:mid]]
                    eval_items = [items[f] for f in aframes[mid:]] or train_items
                W, best_loss, best_step, trace, elapsed = train_adapter(
                    args, model, metric, train_items, eval_items, None,
                    args.device, f"adapter[{cname} qp{qp}]", "adapter_cell")
                extra = dict(adapter_lr=args.adapter_lr, adapter_steps=args.adapter_steps,
                             best_step=best_step, best_loss=best_loss,
                             elapsed_s=elapsed,
                             trace_first=trace[0], trace_last=trace[-1])
                for role, its in [("train", train_items), ("eval", eval_items)]:
                    evaluate_adapter(args, model, metric, W, its, role,
                                     probe="p4_adapter", clip=cname, qp=qp, rec=rec, extra=extra)
                # SVD low-rank eval on eval items
                U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
                for k in args.adapter_lowrank:
                    k = min(k, S.numel())
                    Wk = (U[:, :k] * S[:k]) @ Vh[:k, :]
                    evaluate_adapter(args, model, metric, Wk, eval_items, "eval_rank",
                                     probe="p4_adapter_rank", clip=cname, qp=qp, rec=rec,
                                     extra=dict(rank=k))
                # scale diagnostic on eval items (g multiply residual of W)
                for sc in args.adapter_scale_values:
                    evaluate_adapter(args, model, metric, W * float(sc), eval_items, "eval_scale",
                                     probe="p4_adapter_scale", clip=cname, qp=qp, rec=rec,
                                     extra=dict(scale=float(sc)))
                rec.add(probe="p4_adapter_stats", clip=cname, qp=qp,
                        best_step=best_step, best_loss=best_loss,
                        w_norm=float(W.norm().item()),
                        top1_energy=float((S[0] ** 2 / (S ** 2).sum().clamp_min(1e-12)).item()),
                        top16_energy=float(((S[:min(16, S.numel())] ** 2).sum() /
                                            (S ** 2).sum().clamp_min(1e-12)).item()))

                # cache cross-clip pool for qps 0,7 frames 1-4
                if qp in (0, 7):
                    for f in aframes:
                        cross_pool[(c, qp, f)] = items[f]
                del items
                torch.cuda.empty_cache()
                log(f"=== explore clip[{c}]={cname} qp={qp} done ===")

        # cross-clip adapter folds
        if args.do_cross:
            for held in args.cross_heldout:
                if held not in clips:
                    continue
                train_items = []
                eval_items = []
                for c in clips:
                    for qp in (0, 7):
                        for f in (1, 2, 3, 4):
                            it = cross_pool.get((c, qp, f))
                            if it is None:
                                continue
                            if c == held and f in (3, 4):
                                eval_items.append(it)
                            elif c != held and f in (1, 2):
                                train_items.append(it)
                if not train_items or not eval_items:
                    continue
                log(f"=== cross-clip adapter heldout clip[{held}] train={len(train_items)} eval={len(eval_items)} ===")
                old_steps = args.adapter_steps
                args.adapter_steps = args.cross_steps
                W, best_loss, best_step, trace, elapsed = train_adapter(
                    args, model, metric, train_items, eval_items, None,
                    args.device, f"cross[held{held}]", "adapter_cross")
                args.adapter_steps = old_steps
                cname = f"cross_held{held}"
                for role, its in [("train", train_items), ("eval", eval_items)]:
                    evaluate_adapter(args, model, metric, W, its, role,
                                     probe="p4_adapter_cross", clip=cname, qp=-1, rec=rec,
                                     extra=dict(heldout=held, adapter_lr=args.adapter_lr,
                                                adapter_steps=args.cross_steps,
                                                best_step=best_step, best_loss=best_loss,
                                                elapsed_s=elapsed, trace_first=trace[0],
                                                trace_last=trace[-1]))
                log(f"=== cross-clip adapter heldout clip[{held}] done ===")
    finally:
        rec.close()
    sp = out_root / "results" / f"explore_{args.tag}.meta.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(dict(tag=args.tag, args=vars(args)), f, indent=2,
                  ensure_ascii=False, default=str)
    log(f"meta -> {sp}")
    log("EXPLORE ALL DONE")


if __name__ == "__main__":
    main()
