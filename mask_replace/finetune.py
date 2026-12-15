#!/usr/bin/env python3
"""Fine-tune GVC1D decoder to handle partial mask-token replacement with encoder
target image tokens (source A), then re-evaluate on HEVC-B test.

Training data: progvc720 training clips (NOT HEVC-B/UVG test).
Diagnostic evaluation: fixed baseline test contexts z/cond (from original model)
so bpp is unchanged; evaluates p fraction replacement on original vs fine-tuned decoder.

No CUDA_VISIBLE_DEVICES assignment.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.dlf.src.models.codec_sq_fixbpp import Codec
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test
from data.test_dataset_resize import test_dataset_resize

from mask_replace.run import (
    DATASETS, INDEX_MAP, RATE_GOP_SIZE, RESET_INTERVAL,
    DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, decode_with_mask_transform,
    decoder_target_content, fit_ridge, run_baseline_clip_qp, make_selection,
)


def load_dlf(ckpt_root, device):
    I_cfg = OmegaConf.load(ROOT / "modeling" / "dlf" / "codec_sq_fixbpp_for_test.yaml")
    codec = Codec(**I_cfg.model.params)
    sd = torch.load(str(Path(ckpt_root) / "I_frame" / "DLF.ckpt"), map_location="cpu")["state_dict"]
    sd = {k: v for k, v in sd.items()
          if not (k.startswith("img_loss") or k.startswith("loss.perceptual_loss"))}
    sd = {k: v for k, v in sd.items() if k not in ["epoch_for_strategy", "lmbda_idx", "lmbda_list"]}
    codec.load_state_dict(sd, strict=True)
    codec = codec.to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    return codec


def read_clip_crop(path, n_frames, crop_h, crop_w, seed):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    frames = []
    ok = True
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            ok = False
            break
        frames.append(frame)
    cap.release()
    if not ok or len(frames) < n_frames:
        return None
    h, w = frames[0].shape[:2]
    if h < crop_h or w < crop_w:
        return None
    g = np.random.RandomState(seed)
    y = int(g.randint(0, h - crop_h + 1))
    x = int(g.randint(0, w - crop_w + 1))
    out = []
    for f in frames:
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f = f[y:y + crop_h, x:x + crop_w]
        out.append(torch.from_numpy(f.copy()).permute(2, 0, 1).float() / 255.0)
    return torch.stack(out, dim=0)  # [T,3,H,W] float32


def build_train_items(args, model, dlf, metric, device, rec):
    files = sorted(Path(args.train_part_dir).glob("*.mp4"))
    if args.train_extra_parts:
        for extra in args.train_extra_parts:
            files += sorted(Path(extra).glob("*.mp4"))
    files = files[:args.train_clips]
    log(f"train files selected: {len(files)} from {args.train_part_dir} (first={files[0].name if files else None})")
    items = []
    for idx, fpath in enumerate(files):
        clip = read_clip_crop(fpath, args.train_frames + 1, args.train_crop,
                              args.train_crop, seed=args.seed * 10000 + idx)
        if clip is None:
            log(f"skip unreadable/small clip {fpath.name}")
            continue
        qp = args.train_qps[idx % len(args.train_qps)]
        # I-frame
        ref = clip[0].unsqueeze(0).float().to(device)
        with torch.no_grad():
            enc, _ = dlf.forward_one_frame(ref, return_bpp=True)
        iframe_cpu = enc.detach().cpu().float().clone()
        args._clip_name = f"train_{idx:04d}_{fpath.stem[:24]}"
        args.qp = qp
        args.scale_area = 1.0
        sub_items = run_baseline_clip_qp(
            model, args, clip, iframe_cpu, list(range(1, args.train_frames + 1)),
            device, metric, capture_enc_tokens=True,
        )
        for fi, item in sub_items.items():
            # record train metadata
            item["train_clip"] = fpath.stem
            item["train_clip_idx"] = idx
            item["qp"] = qp
            items.append(item)
        if (idx + 1) % 10 == 0 or idx == 0:
            log(f"train capture {idx+1}/{len(files)} clips, items={len(items)}")
    log(f"train cache built: {len(items)} items")
    rec.add(probe="train_cache", n_items=len(items), n_clips=len(files),
            train_crop=args.train_crop, train_qps=args.train_qps,
            files=[p.name for p in files[:8]])
    return items


def build_test_cache(args, model, dlf, metric, device):
    dcfg = DATASETS[args.eval_dataset]
    ds = test_dataset_resize(dcfg["base"], patch_h=dcfg["patch_h"], patch_w=dcfg["patch_w"],
                             frame_num=max(args.eval_frames) + 1)
    eval_clips = [c for c in parse_int_list(args.eval_clips) if c < len(ds.seqs)]
    frames_by_clip = {}
    names = {}
    for c in eval_clips:
        frames_by_clip[c] = ds[c]
        names[c] = str(ds.seqs[c].get("path", c)).split("/")[-1]
    iframe_cache = {}
    for c in eval_clips:
        ref = frames_by_clip[c][0].unsqueeze(0).float().to(device)
        with torch.no_grad():
            enc, bpp_i = dlf.forward_one_frame(ref, return_bpp=True)
        iframe_cache[c] = (enc.detach().cpu().float().clone(), float(torch.as_tensor(bpp_i).mean().item()))
    cache = {}
    for c in eval_clips:
        cname = names[c]
        for qp in args.eval_qps:
            log(f"test baseline clip={cname} qp={qp}")
            args._clip_name = cname
            args.qp = qp
            args.scale_area = 1.0
            items = run_baseline_clip_qp(
                model, args, frames_by_clip[c], iframe_cache[c][0],
                args.eval_frames, device, metric, capture_enc_tokens=True,
            )
            for f, item in items.items():
                item["clip"] = cname
                item["qp"] = qp
                cache[(cname, qp, f)] = item
    log(f"test cache built: {len(cache)} items")
    return cache


def compute_proj_content(model, item, W, b, mx, sx, device, dtype=None):
    decoder = model.decoder
    enc = item["enc_tokens"].to(device).float()
    enc_n = (enc - mx) / sx
    proj = enc_n @ W + b  # [N,256,1024] float32
    if dtype is None:
        dtype = decoder.mask_token.dtype
    pos = decoder.positional_embedding[1:1 + decoder.grid_size ** 2].detach().to(dtype=dtype)
    return (proj.to(dtype=dtype) + pos.unsqueeze(0))


def eval_test_cache(args, model, metric, cache, W, b, mx, sx, probe_name,
                    rec, p_values, checkpoint=None):
    device = args.device
    decoder = model.decoder
    grid = decoder.grid_size
    dtype = decoder.mask_token.dtype
    results = []
    # precompute content per item once
    content_map = {}
    for key, item in cache.items():
        content_map[key] = compute_proj_content(model, item, W, b, mx, sx, device, dtype=dtype)
    # optionally checkpoint overwrite decoder weights (numpy/torch load) before eval handled by caller
    for key in sorted(cache.keys()):
        cname, qp, f = key
        item = cache[key]
        base = item["baseline_metrics"]
        N = item["z"].shape[0]
        for p in p_values:
            if p <= 0.0:
                if probe_name == "orig_eval":
                    m = base
                else:
                    with torch.no_grad():
                        pred, _ = decode_with_mask_transform(model, item, device, None)
                        m = compute_metrics(metric, item["target"], pred)
            else:
                sel = make_selection(N, grid, p, seed=args.seed + 1000 + f).to(device).unsqueeze(-1)
                content = content_map[key]
                def tf(mask_in, sel=sel, content=content):
                    return torch.where(sel, content.to(dtype=mask_in.dtype), mask_in)
                m = None
                with torch.no_grad():
                    pred, _ = decode_with_mask_transform(model, item, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
            row = dict(probe=probe_name, clip=cname, qp=qp, frame=f, p=float(p),
                       lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                       msssim=m["msssim"],
                       lpips_before=base["lpips"], dists_before=base["dists"],
                       psnr_before=base["psnr"], msssim_before=base["msssim"],
                       delta_lpips=m["lpips"] - base["lpips"],
                       delta_dists=m["dists"] - base["dists"],
                       bpp=item["baseline_bpp"])
            rec.add(**row)
            results.append(row)
        # log progress occasionally
    log(f"{probe_name} done: {len(results)} records")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="ft_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_part_dir",
                   default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr_decoder", type=float, default=5e-5)
    p.add_argument("--lr_adapter", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--p_zero_prob", type=float, default=0.25)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--eval_dataset", default="HEVC_B")
    p.add_argument("--eval_clips", nargs="+", default=["0-4"])
    p.add_argument("--eval_frames", nargs="+", default=["1-4"])
    p.add_argument("--eval_qps", nargs="+", type=int, default=[0, 7])
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--ridge_lam", type=float, default=1.0)
    p.add_argument("--ridge_max_tokens", type=int, default=16384)
    p.add_argument("--skip_eval", type=int, default=0)
    args = p.parse_args()

    args.eval_clips = parse_int_list(args.eval_clips)
    args.eval_frames = parse_int_list(args.eval_frames)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    log(f"args: {vars(args)}")
    log(f"torch={torch.__version__} cuda={torch.version.cuda} device={args.device} "
        f"gpu={torch.cuda.get_device_name(args.gpu)}")

    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    (out_root / "finetune").mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(Path(args.ckpt_root) / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(Path(args.ckpt_root) / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    log("GVC1D loaded (half, frozen initially)")

    metric = VideoMetric_test().to(args.device).eval()
    for p_ in metric.parameters():
        p_.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("metric + DLF loaded")

    rec = Recorder(out_root, "finetune", args.tag)
    try:
        train_items = build_train_items(args, model, dlf, metric, args.device, rec)
        if len(train_items) < 8:
            raise RuntimeError(f"too few train items: {len(train_items)}")
        test_cache = build_test_cache(args, model, dlf, metric, args.device)
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

        # initial projection W from train ridge: encoder hidden -> decoder target tokens
        enc_list = [it["enc_tokens"].to(args.device) for it in train_items]
        tgt_list = [decoder_target_content(model, it["target"], it["stack_shape"], args.device)
                    for it in train_items]
        ridge = fit_ridge(enc_list, tgt_list, lam=args.ridge_lam,
                          max_tokens=args.ridge_max_tokens, seed=args.seed,
                          device=args.device)
        W0 = ridge["W"].to(args.device).float()
        b0 = ridge["my"].to(args.device).float()
        mx = ridge["mx"].to(args.device).float()
        sx = ridge["sx"].to(args.device).float()
        log(f"train ridge r2={ridge['fit_r2']:.4f} W0_norm={W0.norm().item():.3f}")

        # evaluate original decoder on fixed test contexts (zero-shot replacement with W0)
        orig_results = []
        if not args.skip_eval:
            orig_results = eval_test_cache(args, model, metric, test_cache, W0, b0, mx, sx,
                                           "orig_eval", rec, args.eval_p)

        # ---------------- fine-tune decoder + adapter W,b ----------------
        # move decoder to float32 for stable optimization; flash-attn only supports fp16/bf16,
        # so temporarily use eager attention for the small 256x256 training crops
        old_flash_flag = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False
        model.decoder.float()
        for p_ in model.decoder.parameters():
            p_.requires_grad_(True)
        W = nn.Parameter(W0.detach().clone())
        b = nn.Parameter(b0.detach().clone())
        optimizer = torch.optim.AdamW([
            {"params": model.decoder.parameters(), "lr": args.lr_decoder},
            {"params": [W, b], "lr": args.lr_adapter},
        ], weight_decay=args.weight_decay)
        decoder = model.decoder
        grid = decoder.grid_size
        dtype_f = torch.float32
        pos_mask = decoder.positional_embedding[1:1 + grid * grid].detach()  # updated each step? use live
        log(f"fine-tune start steps={args.steps} lr_dec={args.lr_decoder} lr_ad={args.lr_adapter} "
            f"N_train={len(train_items)}")
        loss_hist = []
        t0 = time.time()
        for step in range(1, args.steps + 1):
            it = train_items[random.randrange(len(train_items))]
            if random.random() < args.p_zero_prob:
                p_frac = 0.0
            else:
                p_frac = random.uniform(0.0, 1.0)
            N = it["z"].shape[0]
            sel = make_selection(N, grid, p_frac, seed=args.seed * 100000 + step).to(args.device).unsqueeze(-1)
            enc = it["enc_tokens"].to(args.device).float()
            enc_n = (enc - mx) / sx
            proj = enc_n @ W + b  # [N,256,1024]
            pos_live = decoder.positional_embedding[1:1 + grid * grid]
            content = proj.to(dtype=pos_live.dtype) + pos_live.unsqueeze(0)
            z = it["z"].to(args.device).float()
            cond = {k: (v.to(args.device).float() if torch.is_tensor(v) else v)
                    for k, v in it["cond"].items()}
            ltf = it["long_term_feature"]
            ltf = ltf.to(args.device).float() if torch.is_tensor(ltf) else None
            handle = None
            def pre_hook(mod, xargs, sel=sel, content=content):
                x = xargs[0]
                mask_in = x[:, 1:1 + grid * grid]
                new_mask = torch.where(sel, content.to(dtype=mask_in.dtype), mask_in)
                new_x = torch.cat([x[:, :1], new_mask, x[:, 1 + grid * grid:]], dim=1)
                return (new_x,)
            handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
            try:
                pred, _ = decoder(z, cond, fa_idx=it["fa_idx"],
                                  long_term_feature=ltf, stack_shape=it["stack_shape"])
            finally:
                handle.remove()
            loss = opt_loss(metric, it["target"], pred, args.loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(decoder.parameters()) + [W, b], 1.0)
            optimizer.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                recent = sum(loss_hist[-args.log_every:]) / len(loss_hist[-args.log_every:])
                log(f"ft step {step}/{args.steps} loss={lv:.5f} avg{min(args.log_every,step)}={recent:.5f} "
                    f"p={p_frac:.3f} |W|={W.norm().item():.3f} elapsed={time.time()-t0:.1f}s")
                rec.add(probe="train_step", step=step, loss=lv, loss_avg=recent,
                        p_frac=float(p_frac), w_norm=float(W.norm().item()),
                        elapsed_s=time.time() - t0)

        # save checkpoint (decoder state_dict float32 + adapter + norm stats)
        ckpt_path = out_root / "finetune" / f"{args.tag}_ckpt.pt"
        torch.save(dict(
            decoder_state_dict={k: v.detach().cpu() for k, v in model.decoder.state_dict().items()},
            W=W.detach().cpu(), b=b.detach().cpu(), mx=mx.cpu(), sx=sx.cpu(),
            args=vars(args),
        ), ckpt_path)
        log(f"checkpoint saved {ckpt_path}")
        rec.add(probe="checkpoint", path=str(ckpt_path))

        # evaluate fine-tuned decoder on same fixed test contexts
        ga_module._HAS_FLASH_ATTN = old_flash_flag
        model.decoder.half()
        ft_results = []
        if not args.skip_eval:
            ft_results = eval_test_cache(args, model, metric, test_cache, W.detach(), b.detach(),
                                         mx, sx, "ft_eval", rec, args.eval_p)
        # simple summary
        def agg(rows):
            out = []
            keys = sorted(set((r["clip"], r["qp"], r["p"]) for r in rows))
            for c, q, pp in keys:
                sub = [r for r in rows if r["clip"] == c and r["qp"] == q and r["p"] == pp]
                out.append(dict(clip=c, qp=q, p=pp,
                                lpips=float(np.mean([r["lpips"] for r in sub])),
                                dists=float(np.mean([r["dists"] for r in sub])),
                                psnr=float(np.mean([r["psnr"] for r in sub])),
                                msssim=float(np.mean([r["msssim"] for r in sub])),
                                delta_lpips=float(np.mean([r["delta_lpips"] for r in sub])),
                                delta_dists=float(np.mean([r["delta_dists"] for r in sub]))))
            return out
        summary = dict(orig=agg(orig_results), ft=agg(ft_results))
        sp = out_root / "results" / f"finetune_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), summary=summary), f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
    finally:
        rec.close()
    log("FINETUNE ALL DONE")


if __name__ == "__main__":
    main()
