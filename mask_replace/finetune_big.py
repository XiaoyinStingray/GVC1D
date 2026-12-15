#!/usr/bin/env python3
"""Long fine-tune: larger token->mask adapter + unfrozen decoder, fixed baseline contexts.

50k steps default; progvc720 train+val clips (no HEVC-B/UVG test leakage);
adapter = ridge linear base + large MLP residual branch + depthwise spatial conv;
checkpoint at 1/4, 2/4, 4/4 steps; val p-curve + token controls at milestones;
final diagnostic test eval on HEVC-B fixed baseline contexts.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test
from data.test_dataset_resize import test_dataset_resize

from mask_replace.run import (
    DATASETS, DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, opt_loss, decode_with_mask_transform,
    decoder_target_content, fit_ridge, run_baseline_clip_qp, make_selection,
)
from mask_replace.finetune import load_dlf, read_clip_crop, build_test_cache


class MaskAdapter(nn.Module):
    def __init__(self, in_dim=768, out_dim=1024, hidden=2048, grid=16, use_conv=True):
        super().__init__()
        self.grid = grid
        self.base = nn.Linear(in_dim, out_dim, bias=True)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.use_conv = use_conv
        if use_conv:
            self.dw = nn.Conv2d(out_dim, out_dim, 3, padding=1, groups=out_dim)
            self.pw = nn.Conv2d(out_dim, out_dim, 1)
            nn.init.zeros_(self.pw.weight)
            nn.init.zeros_(self.pw.bias)
        self.register_buffer("mx", torch.zeros(in_dim))
        self.register_buffer("sx", torch.ones(in_dim))

    def init_from_ridge(self, ridge):
        with torch.no_grad():
            self.mx.copy_(ridge["mx"].float())
            self.sx.copy_(ridge["sx"].float().clamp_min(1e-6))
            self.base.weight.copy_(ridge["W"].float().T)
            self.base.bias.copy_(ridge["my"].float())

    def forward(self, enc_raw):
        x = (enc_raw.float() - self.mx) / self.sx
        out = self.base(x) + self.mlp(x)
        if self.use_conv:
            N, L, D = out.shape
            h = w = self.grid
            c = out.reshape(N, h, w, D).permute(0, 3, 1, 2).contiguous()
            c = self.pw(torch.nn.functional.gelu(self.dw(c)))
            out = out + c.permute(0, 2, 3, 1).reshape(N, L, D)
        return out


def collect_files(args):
    files = []
    dirs = [args.train_part_dir] + list(args.train_extra_parts)
    for d in dirs:
        fs = sorted(Path(d).glob("*.mp4"))
        log(f"files from {d}: {len(fs)}")
        files.extend(fs)
    # deterministic order: as concatenated parts, sorted within each
    train_files = files[:args.train_clips]
    val_files = files[args.train_clips:args.train_clips + args.val_clips]
    log(f"selected train={len(train_files)} val={len(val_files)} total_available={len(files)}")
    return train_files, val_files


def build_items_from_files(args, files, model, dlf, metric, device, role, rec=None):
    items = []
    for idx, fpath in enumerate(files):
        clip = read_clip_crop(fpath, args.train_frames + 1, args.train_crop,
                              args.train_crop, seed=args.seed * 10000 + idx)
        if clip is None:
            log(f"skip unreadable/small clip {fpath.name}")
            continue
        qp = args.train_qps[idx % len(args.train_qps)]
        ref = clip[0].unsqueeze(0).float().to(device)
        with torch.no_grad():
            enc, _ = dlf.forward_one_frame(ref, return_bpp=True)
        iframe_cpu = enc.detach().cpu().float().clone()
        args._clip_name = f"{role}_{idx:05d}_{fpath.stem[:28]}"
        args.qp = qp
        args.scale_area = 1.0
        sub_items = run_baseline_clip_qp(
            model, args, clip, iframe_cpu, list(range(1, args.train_frames + 1)),
            device, metric, capture_enc_tokens=True,
        )
        for fi, item in sub_items.items():
            item["train_clip"] = fpath.stem
            item["train_idx"] = idx
            item["clip"] = f"{role}_{idx:05d}_{fpath.stem[:24]}"
            item["qp"] = qp
            item["frame_idx"] = fi
            item.pop("baseline_recon", None)
            if role == "train":
                item.pop("baseline_metrics", None)
            items.append(item)
        if (idx + 1) % 100 == 0 or idx == 0:
            log(f"{role} capture {idx+1}/{len(files)} clips, items={len(items)}")
    log(f"{role} cache built: {len(items)} items from {len(files)} files")
    if rec is not None:
        rec.add(probe=f"{role}_cache", n_items=len(items), n_files=len(files),
                crop=args.train_crop, qps=args.train_qps)
    return items


def make_cache_from_items(items):
    cache = {}
    for it in items:
        key = (it["clip"], it["qp"], it["frame_idx"])
        cache[key] = it
    return cache


def cast_item_for_decoder(item, dtype, device):
    out = dict(item)
    out["z"] = item["z"].to(device=device, dtype=dtype)
    out["cond"] = {k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) else v)
                   for k, v in item["cond"].items()}
    ltf = item.get("long_term_feature", None)
    out["long_term_feature"] = ltf.to(device=device, dtype=dtype) if torch.is_tensor(ltf) else ltf
    return out


def eval_cache_adapter(args, model, metric, cache, adapter, probe_name, rec, p_values,
                       baseline_p0=False, max_items=0):
    device = args.device
    decoder = model.decoder
    grid = decoder.grid_size
    dtype = decoder.mask_token.dtype
    dec_dtype = next(decoder.parameters()).dtype
    items = sorted(cache.items(), key=lambda kv: kv[0])
    if max_items and max_items > 0:
        items = items[:max_items]
    content_by_key = {}
    with torch.no_grad():
        for key, item in items:
            enc = item["enc_tokens"].to(device).float()
            content_by_key[key] = adapter(enc).to(dtype=dtype)
    rows = []
    with torch.no_grad():
        for key, item in items:
            cname, qp, f = key
            base = item.get("baseline_metrics", None)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            N = item["z"].shape[0]
            for p in p_values:
                if p <= 0.0 and baseline_p0 and base is not None:
                    m = base
                elif p <= 0.0:
                    pred, _ = decode_with_mask_transform(model, item_dec, device, None)
                    m = compute_metrics(metric, item["target"], pred)
                else:
                    sel = make_selection(N, grid, p, seed=args.seed + 1000 + f).to(device).unsqueeze(-1)
                    content = content_by_key[key]
                    pos = decoder.positional_embedding[1:1 + grid * grid].detach().to(dtype=dtype)
                    repl = (content.float() + pos.float().unsqueeze(0)).to(dtype=dtype)
                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel, repl.to(dtype=mask_in.dtype), mask_in)
                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                row = dict(probe=probe_name, clip=cname, qp=qp, frame=f, p=float(p),
                           lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                           msssim=m["msssim"],
                           bpp=item.get("baseline_bpp", None))
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                               psnr_before=base["psnr"], msssim_before=base["msssim"],
                               delta_lpips=m["lpips"] - base["lpips"],
                               delta_dists=m["dists"] - base["dists"])
                rec.add(**row)
                rows.append(row)
    log(f"{probe_name} done: {len(rows)} records")
    return rows


def eval_token_controls(args, model, metric, cache, adapter, probe_name, rec, p=0.25, max_items=32):
    device = args.device
    decoder = model.decoder
    grid = decoder.grid_size
    dtype = decoder.mask_token.dtype
    dec_dtype = next(decoder.parameters()).dtype
    items = sorted(cache.items(), key=lambda kv: kv[0])[:max_items]
    if len(items) < 2:
        return []
    with torch.no_grad():
        contents = []
        for key, item in items:
            enc = item["enc_tokens"].to(device).float()
            c = adapter(enc)
            pos = decoder.positional_embedding[1:1 + grid * grid].detach().to(dtype=dtype)
            contents.append((c.float() + pos.float().unsqueeze(0)).to(dtype=dtype))
    rows = []
    with torch.no_grad():
        for i, (key, item) in enumerate(items):
            cname, qp, f = key
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            N = item["z"].shape[0]
            sel = make_selection(N, grid, p, seed=args.seed + 1000 + f).to(device).unsqueeze(-1)
            true_c = contents[i]
            shuf = true_c.reshape(-1, true_c.shape[-1])
            g = torch.Generator(device="cpu").manual_seed(args.seed + 333 + f)
            shuf = shuf[torch.randperm(shuf.shape[0], generator=g).to(device)].reshape_as(true_c)
            wrong_c = contents[(i + max(1, len(items) // 2)) % len(items)]
            base = item.get("baseline_metrics", None)
            for cname_ctrl, content in [("true", true_c), ("shuffled", shuf), ("wrong_frame", wrong_c)]:
                def tf(mask_in, sel=sel, repl=content):
                    return torch.where(sel, repl.to(dtype=mask_in.dtype), mask_in)
                pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                row = dict(probe=probe_name, control=cname_ctrl, clip=cname, qp=qp, frame=f,
                           p=p, lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                           msssim=m["msssim"])
                rec.add(**row)
                rows.append(row)
    log(f"{probe_name} controls done: {len(rows)} records")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="ft2_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr_decoder", type=float, default=2e-5)
    p.add_argument("--lr_adapter", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--p_zero_prob", type=float, default=0.30)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--eval_dataset", default="HEVC_B")
    p.add_argument("--eval_clips", nargs="+", default=["0-4"])
    p.add_argument("--eval_frames", nargs="+", default=["1-4"])
    p.add_argument("--eval_qps", nargs="+", type=int, default=[0, 7])
    p.add_argument("--adapter_hidden", type=int, default=2048)
    p.add_argument("--adapter_conv", type=int, default=1)
    p.add_argument("--ridge_lam", type=float, default=1.0)
    p.add_argument("--ridge_max_tokens", type=int, default=16384)
    p.add_argument("--milestone_ctrl", type=int, default=1)
    p.add_argument("--val_eval_items", type=int, default=128)
    p.add_argument("--val_ctrl_items", type=int, default=32)
    p.add_argument("--skip_test_eval", type=int, default=0)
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
    metric = VideoMetric_test().to(args.device).eval()
    for p_ in metric.parameters():
        p_.requires_grad_(False)
    dlf = load_dlf(args.ckpt_root, args.device)
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "finetune2", args.tag)
    try:
        train_files, val_files = collect_files(args)
        train_items = build_items_from_files(args, train_files, model, dlf, metric, args.device, "train", rec)
        val_items = build_items_from_files(args, val_files, model, dlf, metric, args.device, "val", rec) if val_files else []
        val_cache = make_cache_from_items(val_items)
        test_cache = {}
        if not args.skip_test_eval:
            test_cache = build_test_cache(args, model, dlf, metric, args.device)
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

        # ridge init on a sample of train items
        random.seed(args.seed)
        fit_items = random.sample(train_items, min(len(train_items), 64))
        enc_list = [it["enc_tokens"].to(args.device) for it in fit_items]
        tgt_list = [decoder_target_content(model, it["target"], it["stack_shape"], args.device)
                    for it in fit_items]
        ridge = fit_ridge(enc_list, tgt_list, lam=args.ridge_lam,
                          max_tokens=args.ridge_max_tokens, seed=args.seed,
                          device=args.device)
        log(f"ridge init r2={ridge['fit_r2']:.4f}")

        decoder = model.decoder
        grid = decoder.grid_size
        adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                              hidden=args.adapter_hidden, grid=grid,
                              use_conv=bool(args.adapter_conv)).to(args.device).float()
        adapter.init_from_ridge(ridge)
        n_adapter = sum(p.numel() for p in adapter.parameters())
        n_decoder = sum(p.numel() for p in decoder.parameters())
        log(f"adapter params={n_adapter/1e6:.2f}M decoder params={n_decoder/1e6:.2f}M")

        # evaluate original decoder + base adapter (zero residual branch) on test
        orig_rows = []
        if not args.skip_test_eval:
            adapter.eval()
            orig_rows = eval_cache_adapter(args, model, metric, test_cache, adapter,
                                           "orig_eval", rec, args.eval_p, baseline_p0=True)

        # train decoder + adapter in fp32 with eager attention
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False
        decoder.float()
        for p_ in decoder.parameters():
            p_.requires_grad_(True)
        optimizer = torch.optim.AdamW([
            {"params": decoder.parameters(), "lr": args.lr_decoder},
            {"params": adapter.parameters(), "lr": args.lr_adapter},
        ], weight_decay=args.weight_decay)

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        milestones = sorted(set([args.steps // 4, args.steps // 2, args.steps]))
        log(f"fine-tune start steps={args.steps} milestones={milestones} "
            f"N_train={len(train_items)} N_val={len(val_items)}")
        loss_hist = []
        t0 = time.time()
        for step in range(1, args.steps + 1):
            it = random.choice(train_items)
            if random.random() < args.p_zero_prob:
                p_frac = 0.0
            else:
                p_frac = random.uniform(0.0, 1.0)
            N = it["z"].shape[0]
            sel = make_selection(N, grid, p_frac, seed=args.seed * 100000 + step).to(args.device).unsqueeze(-1)
            enc = it["enc_tokens"].to(args.device)
            content_tok = adapter(enc)  # [N,256,1024] float32
            pos_live = decoder.positional_embedding[1:1 + grid * grid]
            content = content_tok.to(dtype=pos_live.dtype) + pos_live.unsqueeze(0)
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
            torch.nn.utils.clip_grad_norm_(list(decoder.parameters()) + list(adapter.parameters()), 1.0)
            optimizer.step()
            scheduler.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                lr_d = optimizer.param_groups[0]["lr"]
                log(f"ft step {step}/{args.steps} loss={lv:.5f} avg{min(args.log_every,step)}={recent:.5f} "
                    f"p={p_frac:.3f} lr_d={lr_d:.2e} elapsed={time.time()-t0:.1f}s")
                rec.add(probe="train_step", step=step, loss=lv, loss_avg=recent,
                        p_frac=float(p_frac), lr_decoder=float(lr_d),
                        elapsed_s=time.time() - t0)
            if step in milestones:
                # save milestone checkpoint (decoder fp32 + adapter)
                ckpt_path = out_root / "finetune" / f"{args.tag}_step{step}.pt"
                torch.save(dict(
                    step=step,
                    decoder_state_dict={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                    adapter_state_dict={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                    args=vars(args),
                ), ckpt_path)
                log(f"milestone ckpt saved {ckpt_path}")
                rec.add(probe="milestone_ckpt", step=step, path=str(ckpt_path))
                if len(val_cache) > 0:
                    adapter.eval()
                    eval_cache_adapter(args, model, metric, val_cache, adapter,
                                       f"val_step{step}", rec, args.eval_p, baseline_p0=False,
                                       max_items=args.val_eval_items)
                    if args.milestone_ctrl:
                        eval_token_controls(args, model, metric, val_cache, adapter,
                                            f"val_ctrl_step{step}", rec, p=0.25,
                                            max_items=args.val_ctrl_items)
                    adapter.train()

        # restore eval mode / flash attention / half decoder
        ga_module._HAS_FLASH_ATTN = old_flash
        model.decoder.half()
        adapter.eval()
        ft_rows = []
        if not args.skip_test_eval:
            ft_rows = eval_cache_adapter(args, model, metric, test_cache, adapter,
                                         "ft_eval", rec, args.eval_p, baseline_p0=False)
        # summary aggregation
        def agg(rows):
            out = []
            keys = sorted(set((r["clip"], r["qp"], r["p"]) for r in rows))
            for c, q, pp in keys:
                sub = [r for r in rows if r["clip"] == c and r["qp"] == q and r["p"] == pp]
                out.append(dict(clip=c, qp=q, p=pp, n=len(sub),
                                lpips=float(np.mean([r["lpips"] for r in sub])),
                                dists=float(np.mean([r["dists"] for r in sub])),
                                psnr=float(np.mean([r["psnr"] for r in sub])),
                                msssim=float(np.mean([r["msssim"] for r in sub]))))
            return out
        sp = out_root / "results" / f"finetune2_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), orig=agg(orig_rows), ft=agg(ft_rows)),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
    finally:
        rec.close()
    log("FINETUNE2 ALL DONE")


if __name__ == "__main__":
    main()
