#!/usr/bin/env python3
"""GVC1D decoder mask-token amortization-gap diagnostics.

Four states (see docs/mask_replace/states.md):
  s0_base : baseline learned mask + zero/random mask controls
  s1_opt  : per-frame / per-video global mask residual optimization (oracle gap)
  s2_enc  : replace mask tokens with encoder discarded target patch tokens (A)
  s3_dec  : replace mask tokens with decoder-native target patch tokens (B)

All states keep the baseline codec bitstream / z_hat / dpb context fixed and
diagnose only the GVC1D decoder side.  No CUDA_VISIBLE_DEVICES assignment.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.dlf.src.models.codec_sq_fixbpp import Codec
from evaluator import VideoMetric_test
from data.test_dataset_resize import test_dataset_resize

DATASETS = {
    "HEVC_B": dict(base="datasets/PNG_BT709/HEVC_B", patch_w=1792, patch_h=1024, frames=96),
    "UVG": dict(base="datasets/PNG_BT709/UVG", patch_w=1792, patch_h=1024, frames=96),
    "MCL-JCV": dict(base="datasets/PNG_BT709/MCL-JCV", patch_w=1792, patch_h=1024, frames=96),
}
INDEX_MAP = [0, 1, 0, 2, 0, 2, 0, 2]
RATE_GOP_SIZE = 8
RESET_INTERVAL = 32

DEFAULT_CKPT = "/gdata1/zhaojy/models/GVC1D/ckpts"
DEFAULT_OUT = "/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_int_list(values):
    out = []
    for v in values:
        for part in str(v).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
    return out


def snapshot_tensor(t):
    if t is None:
        return None
    if torch.is_tensor(t):
        return t.detach().cpu().clone()
    return copy.deepcopy(t)


def snapshot_cond(cond):
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu().clone()
        else:
            out[k] = copy.deepcopy(v)
    return out


def to_device_cond(cond, device):
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


class Recorder:
    def __init__(self, out_root, state, tag):
        self.dir = Path(out_root) / "results"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.tag = tag
        self.path = self.dir / f"{state}_{tag}.jsonl"
        self.f = open(self.path, "a", buffering=1, encoding="utf-8")

    def add(self, **kw):
        rec = {"state": self.state, "tag": self.tag, "ts": time.time(), **kw}
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def close(self):
        self.f.close()

    def write_summary(self, summary):
        p = self.dir / f"{self.state}_{self.tag}.summary.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        return p


def compute_metrics(metric, gt_cpu, recon):
    """Same metric call shape as test.py (B=1, T=1)."""
    device = recon.device
    x = gt_cpu.to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(1)  # [1,1,3,H,W]
    xh = recon.detach().float().clamp(0.0, 1.0).unsqueeze(1)  # [1,1,3,H,W]
    with torch.no_grad():
        m = metric(x, xh, is_01=True)
    return {k: float(torch.as_tensor(v).reshape(-1).mean().item()) for k, v in m.items()}


def opt_loss(metric, gt_cpu, pred, loss_type):
    device = pred.device
    x = gt_cpu.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1,3,H,W]
    xh = pred.float().clamp(0.0, 1.0)
    if loss_type == "mse":
        return F.mse_loss(xh, x)
    lp = metric.lpips_metric(x, xh, normalize=True).mean()
    di = metric.dists_metric(x, xh).mean()
    return lp + di


def decode_with_mask_transform(model, item, device, mask_transform=None):
    """Call GVC1DDecoder directly with cached z/cond; optionally transform the
    256 mask patch positions entering decoder.ln_pre (positions 1..256)."""
    decoder = model.decoder
    grid = decoder.grid_size
    z = item["z"].to(device)
    cond = to_device_cond(item["cond"], device)
    ltf = item["long_term_feature"]
    if torch.is_tensor(ltf):
        ltf = ltf.to(device)
    handle = None
    if mask_transform is not None:
        def pre_hook(mod, args):
            x = args[0]
            mask_in = x[:, 1:1 + grid * grid]
            new_mask = mask_transform(mask_in)
            new_x = torch.cat([x[:, :1], new_mask, x[:, 1 + grid * grid:]], dim=1)
            return (new_x,)
        handle = decoder.ln_pre.register_forward_pre_hook(pre_hook)
    try:
        decoded, feature = decoder(
            z, cond,
            fa_idx=item["fa_idx"],
            long_term_feature=ltf,
            stack_shape=item["stack_shape"],
        )
    finally:
        if handle is not None:
            handle.remove()
    return decoded, feature


def decoder_target_content(model, target_cpu, stack_shape, device):
    """Decoder-native target patch tokens from decoder.cond_patch_embed(target)."""
    decoder = model.decoder
    dtype = decoder.cond_patch_embed.weight.dtype
    x = target_cpu.to(device=device, dtype=dtype).unsqueeze(0)  # [1,3,H,W]
    with torch.no_grad():
        feat = decoder.cond_patch_embed(x)  # [1,width,H/16,W/16]
        nH, nW = stack_shape
        feat = rearrange(
            feat, "B C (nH h) (nW w) -> (B nH nW) C h w",
            h=16, w=16, nH=nH, nW=nW,
        ).contiguous()
        feat = feat.reshape(feat.shape[0], feat.shape[1], -1).permute(0, 2, 1).contiguous()
    return feat.detach()  # [N,256,width]


def fit_ridge(enc_list, target_list, lam=1.0, max_tokens=16384, seed=0, device="cuda"):
    """Fit standardized ridge X(768)->Y(1024) in float32 on GPU tensors."""
    X = torch.cat([t.reshape(-1, t.shape[-1]).float() for t in enc_list], dim=0).to(device)
    Y = torch.cat([t.reshape(-1, t.shape[-1]).float() for t in target_list], dim=0).to(device)
    M = X.shape[0]
    if M > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(M, generator=g)[:max_tokens].to(X.device)
        X = X[idx]
        Y = Y[idx]
    mx = X.mean(dim=0)
    sx = X.std(dim=0).clamp_min(1e-6)
    my = Y.mean(dim=0)
    Xn = (X - mx) / sx
    Yc = Y - my
    A = Xn.T @ Xn
    A = A + lam * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    Bmat = Xn.T @ Yc
    W  = torch.linalg.solve(A, Bmat)  # [768,1024]
    fit_mse = float(((Xn @ W + my - Y) ** 2).mean().item())
    target_var = float(Y.var(dim=0).mean().item()) + 1e-12
    return dict(mx=mx.detach().cpu(), sx=sx.detach().cpu(),
                my=my.detach().cpu(), W=W.detach().cpu(), fit_mse=fit_mse,
                target_var=target_var, fit_r2=1.0 - fit_mse / target_var)


def apply_ridge(ridge, enc_tokens_cpu, device):
    dtype = None
    X = enc_tokens_cpu.reshape(-1, enc_tokens_cpu.shape[-1]).float()
    Xn = (X - ridge["mx"]) / ridge["sx"]
    Y = Xn @ ridge["W"] + ridge["my"]
    return Y.reshape(*enc_tokens_cpu.shape[:-1], Y.shape[-1])


def make_selection(N, grid, frac, seed):
    total = N * grid * grid
    k = int(round(frac * total))
    sel = torch.zeros(total, dtype=torch.bool)
    if k > 0:
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(total, generator=g)
        sel[perm[:k]] = True
    return sel.reshape(N, grid * grid)


def run_baseline_clip_qp(model, args, frames_tensor, iframe_encoded_cpu, selected_frames,
                         device, metric, capture_enc_tokens):
    """Run exact test.py-style trajectory over frames 1..max_frame; capture decoder
    inputs and (optionally) encoder discarded target image hidden tokens for
    selected_frames."""
    grid = model.decoder.grid_size
    handles = []
    state = {"frame": None, "dec": None, "enc": None, "selected": set(selected_frames)}

    def dec_pre_hook(mod, args_, kwargs_):
        if state["frame"] in state["selected"]:
            z = args_[0]
            cond = args_[1] if len(args_) > 1 else kwargs_.get("cond")
            kw = kwargs_
            state["dec"] = dict(
                z=z.detach().cpu().clone(),
                cond=snapshot_cond(cond),
                fa_idx=kw.get("fa_idx"),
                long_term_feature=snapshot_tensor(kw.get("long_term_feature")),
                stack_shape=kw.get("stack_shape"),
            )

    def enc_hook(mod, inp, out):
        if state["frame"] in state["selected"] and torch.is_tensor(out) and out.dim() == 3:
            # encoder transformer output: (L, N=B*nH*nW, D); image tokens are 1..256
            toks = out[1:1 + grid * grid].detach().permute(1, 0, 2).contiguous()
            state["enc"] = toks.cpu().clone()

    handles.append(model.decoder.register_forward_pre_hook(dec_pre_hook, with_kwargs=True))
    if capture_enc_tokens:
        handles.append(model.encoder.transformer[-1].register_forward_hook(enc_hook))

    items = {}
    max_frame = max(selected_frames)
    dpb = {
        "ref_frame": iframe_encoded_cpu.to(device=device).half(),
        "ref_feature": None,
        "long_term_mem": None,
    }
    t0 = time.time()
    try:
        for frame_idx in range(1, max_frame + 1):
            state["frame"] = frame_idx
            state["dec"] = None
            state["enc"] = None
            if RESET_INTERVAL > 0 and frame_idx % RESET_INTERVAL == 1:
                dpb["ref_feature"] = None
                dpb["long_term_mem"] = None
            fa_idx = INDEX_MAP[frame_idx % RATE_GOP_SIZE]
            cur_frame = frames_tensor[frame_idx].unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.no_grad():
                out = model.forward_one_frame(cur_frame, dpb, [args.qp], fa_idx=fa_idx)
            dpb = out["dpb"]
            if frame_idx in state["selected"]:
                if state["dec"] is None:
                    raise RuntimeError(f"decoder pre-hook did not fire at frame {frame_idx}")
                if capture_enc_tokens and state["enc"] is None:
                    raise RuntimeError(f"encoder hook did not capture tokens at frame {frame_idx}")
                target_cpu = frames_tensor[frame_idx].clone()
                recon = dpb["ref_frame"].detach()
                m = compute_metrics(metric, target_cpu, recon)
                bpp = float(torch.as_tensor(out["bpp"]).float().mean().item()) * args.scale_area
                item = dict(state["dec"])
                item.update(
                    frame_idx=frame_idx,
                    target=target_cpu,
                    baseline_metrics=m,
                    baseline_bpp=bpp,
                    baseline_recon=recon.detach().cpu().half().clone(),
                    enc_tokens=state["enc"] if capture_enc_tokens else None,
                )
                items[frame_idx] = item
                log(f"baseline clip={args._clip_name} qp={args.qp} frame={frame_idx} "
                    f"lpips={m['lpips']:.5f} dists={m['dists']:.5f} psnr={m['psnr']:.3f} bpp={bpp:.6f}")
    finally:
        for h in handles:
            h.remove()
    log(f"baseline trajectory clip={args._clip_name} qp={args.qp} max_frame={max_frame} "
        f"elapsed={time.time()-t0:.1f}s")
    return items


def state0(args, model, metric, items, args_clip, rec):
    grid = model.decoder.grid_size
    N = next(iter(items.values()))["z"].shape[0]
    dtype = model.decoder.mask_token.dtype

    pos = model.decoder.positional_embedding[1:1 + grid * grid].detach().to(dtype)  # [256,D]
    mask_tok = model.decoder.mask_token.detach()
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    rand_tok = (torch.randn(mask_tok.shape, generator=g, dtype=torch.float32)
                * mask_tok.detach().float().cpu().std()).to(device=args.device, dtype=dtype)
    recs = []
    for frame_idx in sorted(items):
        item = items[frame_idx]
        target = item["target"]
        base = item["baseline_metrics"]
        # verify replay matches baseline exactly
        with torch.no_grad():
            replay, _ = decode_with_mask_transform(model, item, args.device, None)
            maxdiff = float((replay.detach().float().clamp(0, 1) -
                             item["baseline_recon"].to(args.device).float().clamp(0, 1)).abs().max().item())
        if maxdiff > 2e-3:
            log(f"WARN replay != baseline maxdiff={maxdiff:.5f} clip={args_clip} qp={args.qp} frame={frame_idx}")
        recs.append(rec.add(clip=args_clip, qp=args.qp, frame=frame_idx, variant="learned",
                            max_abs_diff_replay=maxdiff, **base))
        variants = {}
        variants["zero"] = lambda mask_in, pos=pos: pos.unsqueeze(0).expand_as(mask_in).clone()
        variants["random"] = lambda mask_in, pos=pos, rt=rand_tok: (
            rt.to(dtype=mask_in.dtype, device=mask_in.device) + pos.unsqueeze(0)
        ).expand_as(mask_in).clone()
        for name, tf in variants.items():
            with torch.no_grad():
                out, _ = decode_with_mask_transform(model, item, args.device, tf)
                m = compute_metrics(metric, target, out)
            recs.append(rec.add(clip=args_clip, qp=args.qp, frame=frame_idx, variant=name, **m))
    return recs


def optimize_delta(args, model, metric, items, frames_used, granularity, rec, clip, qp, tag):
    """Optimize global delta [1,1,D] on frames_used (one frame for frame-granularity,
    all frames in frames_used for video-granularity)."""
    grid = model.decoder.grid_size
    D = model.decoder.width
    delta = torch.zeros(1, 1, D, device=args.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=args.lr)
    n_frames = len(frames_used)
    trace = []
    best_loss = float("inf")
    best_delta = delta.detach().clone()
    best_step = -1
    t0 = time.time()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for frame_idx in frames_used:
            item = items[frame_idx]
            pred, _ = decode_with_mask_transform(
                model, item, args.device,
                lambda mask_in, d=delta: mask_in + d.to(mask_in.dtype),
            )
            loss = opt_loss(metric, item["target"], pred, args.loss) / n_frames
            loss.backward()
            step_loss += float(loss.detach().item())
        trace.append(step_loss)
        if step_loss < best_loss:
            best_loss = step_loss
            best_delta = delta.detach().clone()
            best_step = step
        opt.step()
        if step == 0 or (step + 1) % max(1, args.steps // 5) == 0 or step == args.steps - 1:
            log(f"opt {granularity} clip={clip} qp={qp} frames={frames_used} "
                f"step={step+1}/{args.steps} loss={step_loss:.5f} best={best_loss:.5f}@{best_step} "
                f"|delta|={delta.norm().item():.5f}")
    delta = best_delta
    delta_cpu = delta.detach().squeeze(0).squeeze(0).cpu().float()
    # evaluate on all frames_used with best delta
    with torch.no_grad():
        for frame_idx in frames_used:
            item = items[frame_idx]
            pred, _ = decode_with_mask_transform(
                model, item, args.device,
                lambda mask_in, d=delta: mask_in + d.to(mask_in.dtype),
            )
            m = compute_metrics(metric, item["target"], pred)
            rec.add(
                clip=clip, qp=qp, frame=frame_idx, variant="opt_mask",
                granularity=granularity, frames_used=frames_used,
                steps=args.steps, best_step=best_step, lr=args.lr, loss_type=args.loss,
                delta_norm=float(delta_cpu.norm().item()),
                best_loss=float(best_loss),
                lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"], msssim=m["msssim"],
                lpips_before=item["baseline_metrics"]["lpips"],
                dists_before=item["baseline_metrics"]["dists"],
                psnr_before=item["baseline_metrics"]["psnr"],
                msssim_before=item["baseline_metrics"]["msssim"],
                lpips_after=m["lpips"], dists_after=m["dists"],
                psnr_after=m["psnr"], msssim_after=m["msssim"],
                delta_lpips=m["lpips"] - item["baseline_metrics"]["lpips"],
                delta_dists=m["dists"] - item["baseline_metrics"]["dists"],
                bpp=item["baseline_bpp"],
                opt_elapsed_s=time.time() - t0,
                trace_first=trace[0] if trace else None,
                trace_last=trace[-1] if trace else None,
            )
    return delta_cpu


def state1(args, model, metric, items, clip, qp, rec):
    D = model.decoder.width
    frames_sorted = sorted(items)
    out_deltas = {}
    # per-frame optimization
    per_frame_used = frames_sorted[:args.max_frames_s1] if args.max_frames_s1 > 0 else frames_sorted
    for frame_idx in per_frame_used:
        log(f"s1 per-frame clip={clip} qp={qp} frame={frame_idx}")
        d = optimize_delta(args, model, metric, items, [frame_idx], "frame", rec,
                           clip, qp, args.tag)
        out_deltas[frame_idx] = d
    # video-shared optimization
    if args.video_steps > 0:
        vid_frames = frames_sorted[:args.max_frames_video] if args.max_frames_video > 0 else frames_sorted
        old_steps = args.steps
        args.steps = args.video_steps
        log(f"s1 video-shared clip={clip} qp={qp} frames={vid_frames}")
        dv = optimize_delta(args, model, metric, items, vid_frames, "video", rec,
                            clip, qp, args.tag)
        args.steps = old_steps
        out_deltas["_video"] = dv
    # delta consistency / PCA analysis
    if len(out_deltas) > 0:
        keys = [k for k in out_deltas if isinstance(k, int)]
        if len(keys) >= 2:
            M = torch.stack([out_deltas[k] for k in keys], dim=0)  # [F,D]
            norms = M.norm(dim=1).clamp_min(1e-8)
            cos = (M @ M.T) / (norms[:, None] * norms[None, :])
            off = cos[~torch.eye(len(keys), dtype=torch.bool)]
            # PCA
            Mc = M - M.mean(dim=0, keepdim=True)
            U, S, Vh = torch.linalg.svd(Mc, full_matrices=False)
            energy = (S ** 2)
            tot = energy.sum().clamp_min(1e-12)
            cum = torch.cumsum(energy, dim=0) / tot
            summary = dict(
                clip=clip, qp=qp, n_frames=len(keys),
                mean_delta_norm=float(norms.mean().item()),
                mean_pair_cos=float(off.mean().item()) if off.numel() > 0 else 1.0,
                min_pair_cos=float(off.min().item()) if off.numel() > 0 else 1.0,
                energy_top1=float(cum[0].item()),
                energy_top4=float(cum[min(3, len(cum) - 1)].item()),
                energy_top16=float(cum[min(15, len(cum) - 1)].item()),
                energy_top64=float(cum[min(63, len(cum) - 1)].item()),
            )
            log("s1 delta stats " + json.dumps(summary, ensure_ascii=False))
            rec.add(**{k: v for k, v in summary.items()}, variant="delta_stats")
    return out_deltas


def state_replace(args, model, metric, items, clip, qp, rec, mode):
    """mode = 'enc' (state 2 A) or 'dec' (state 3 B)."""
    grid = model.decoder.grid_size
    decoder = model.decoder
    dtype = decoder.mask_token.dtype
    device = args.device
    N = next(iter(items.values()))["z"].shape[0]
    pos_mask = decoder.positional_embedding[1:1 + grid * grid].detach().to(device=device, dtype=dtype)
    frames_sorted = sorted(items)

    # prepare replacement content per frame
    content = {}
    if mode == "dec":
        for f in frames_sorted:
            content[f] = decoder_target_content(model, items[f]["target"],
                                                items[f]["stack_shape"], device)
    else:
        enc_list = [items[f]["enc_tokens"].to(device) for f in frames_sorted]
        if any(t is None for t in enc_list):
            raise RuntimeError("encoder tokens were not captured for s2")
        # target for ridge: decoder cond_patch_embed(target_frame) tokens
        tgt_list = [decoder_target_content(model, items[f]["target"],
                                           items[f]["stack_shape"], device)
                    for f in frames_sorted]
        ridge = fit_ridge(enc_list, tgt_list, lam=args.ridge_lam,
                          max_tokens=args.ridge_max_tokens, seed=args.seed,
                          device=device)
        log(f"s2 ridge clip={clip} qp={qp} fit_mse={ridge['fit_mse']:.6f} "
            f"r2={ridge['fit_r2']:.4f}")
        rec.add(clip=clip, qp=qp, variant="ridge_fit", fit_mse=ridge["fit_mse"],
                fit_r2=ridge["fit_r2"], lam=args.ridge_lam)
        # token scale diagnostics
        if enc_list:
            enc_norm = float(enc_list[0].float().norm(dim=-1).mean().item())
            tgt_norm = float(tgt_list[0].float().norm(dim=-1).mean().item())
            mask_norm = float(model.decoder.mask_token.detach().float().norm().item())
            rec.add(clip=clip, qp=qp, variant="token_stats",
                    enc_token_norm=enc_norm, target_token_norm=tgt_norm,
                    mask_token_norm=mask_norm)
        for f in frames_sorted:
            proj = apply_ridge(ridge, items[f]["enc_tokens"], device)
            content[f] = proj.to(device=device, dtype=dtype)

    fractions = args.fractions
    mask_content_norm = float(decoder.mask_token.detach().float().norm().item())
    recs = []
    for f in frames_sorted:
        item = items[f]
        target = item["target"]
        base = item["baseline_metrics"]
        raw_content = content[f].float()  # [N,256,D]
        norm_content = raw_content * (mask_content_norm /
                                       raw_content.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        norm_content = norm_content.to(dtype=dtype)
        raw_content = raw_content.to(dtype=dtype)
        for suffix, content_mode in (("", raw_content), ("_norm", norm_content)):
            variant = f"s{mode}_replace{suffix}"
            recs.append(rec.add(clip=clip, qp=qp, frame=f, variant=variant,
                                fraction=0.0, lpips=base["lpips"], dists=base["dists"],
                                psnr=base["psnr"], msssim=base["msssim"],
                                bpp=item["baseline_bpp"]))
            repl_content = content_mode + pos_mask.unsqueeze(0)
            for frac in fractions:
                if frac <= 0.0:
                    continue
                sel = make_selection(N, grid, frac, seed=args.seed + 1000 + f).to(device)
                sel = sel.unsqueeze(-1)
                def tf(mask_in, sel=sel, repl=repl_content):
                    return torch.where(sel, repl.to(dtype=mask_in.dtype), mask_in)
                with torch.no_grad():
                    out, _ = decode_with_mask_transform(model, item, device, tf)
                    m = compute_metrics(metric, target, out)
                recs.append(rec.add(
                    clip=clip, qp=qp, frame=f, variant=variant,
                    fraction=frac, selected_frac=float(sel.float().mean().item()),
                    **m,
                    delta_lpips=m["lpips"] - base["lpips"],
                    delta_dists=m["dists"] - base["dists"],
                    bpp=item["baseline_bpp"],
                ))
    return recs


def aggregate_records(records, state):
    # group records that have metric fields
    groups = {}
    for r in records:
        if "lpips" not in r or "dists" not in r:
            continue
        if r.get("variant") in ("delta_stats", "ridge_fit"):
            continue
        key = (
            str(r.get("clip")), str(r.get("qp")), str(r.get("variant")),
            str(r.get("granularity", "")), str(r.get("fraction", "")),
            str(r.get("steps", "")),
        )
        g = groups.setdefault(key, {k: [] for k in
                                    ["lpips", "dists", "psnr", "msssim", "bpp",
                                     "delta_lpips", "delta_dists"]})
        for k in g:
            if k in r and r[k] is not None:
                g[k].append(float(r[k]))
    summary = []
    for key, g in sorted(groups.items()):
        row = dict(zip(["clip", "qp", "variant", "granularity", "fraction", "steps"], key))
        for k, vals in g.items():
            if vals:
                row[k + "_mean"] = sum(vals) / len(vals)
                row[k + "_n"] = len(vals)
        summary.append(row)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--states", nargs="+", default=["s0"], choices=["s0", "s1", "s2", "s3"])
    p.add_argument("--dataset", default="HEVC_B", choices=list(DATASETS.keys()))
    p.add_argument("--data_root", default=None,
                   help="dataset subset root (default: DATASETS[dataset]['base'])")
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--clips", nargs="+", default=["0-4"])
    p.add_argument("--frames", nargs="+", default=["1-8"], help="P-frame indices (frame 0 is I-frame)")
    p.add_argument("--qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20, help="s1 per-frame / general opt steps")
    p.add_argument("--video_steps", type=int, default=10, help="s1 video-shared opt steps (0=disable)")
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--max_frames_s1", type=int, default=0)
    p.add_argument("--max_frames_video", type=int, default=0)
    p.add_argument("--fractions", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--ridge_lam", type=float, default=1.0)
    p.add_argument("--ridge_max_tokens", type=int, default=16384)
    p.add_argument("--skip_replay_check", action="store_true")
    args = p.parse_args()

    args.clips = parse_int_list(args.clips)
    args.frames = parse_int_list(args.frames)
    args.states = list(dict.fromkeys(args.states))
    if not args.frames or min(args.frames) < 1:
        raise ValueError("frames must be >= 1 (frame 0 is I-frame from DLF)")
    if args.qps and len(args.qps) == 1:
        args.qps = parse_int_list(args.qps)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)

    log(f"args: {vars(args)}")
    log(f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"device={args.device} name={torch.cuda.get_device_name(args.gpu)}")

    dcfg = DATASETS[args.dataset]
    data_root = args.data_root or dcfg["base"]
    ckpt_root = Path(args.ckpt_root)
    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    args.scale_area = 1.0

    # dataset & selected frames (only load up to max frame needed)
    max_frame = max(args.frames)
    ds = test_dataset_resize(data_root, patch_h=dcfg["patch_h"], patch_w=dcfg["patch_w"],
                             frame_num=max_frame + 1)
    n_clips = len(ds.seqs)
    clips = [c for c in args.clips if c < n_clips]
    if not clips:
        raise ValueError(f"no valid clips {args.clips} (len={n_clips})")
    log(f"dataset={args.dataset} data_root={data_root} n_clips={n_clips} clips={clips} "
        f"frames={args.frames} qps={args.qps}")

    frames_by_clip = {}
    clip_names = {}
    for c in clips:
        frames_by_clip[c] = ds[c]  # CPU float32 [max_frame+1,3,H,W]
        seq = ds.seqs[c]
        clip_names[c] = str(seq.get("path", c)).split("/")[-1]
        log(f"loaded clip[{c}]={clip_names[c]} shape={tuple(frames_by_clip[c].shape)}")

    # model GVC1D
    cfg = OmegaConf.load(ckpt_root / "32x16" / "config.yaml")
    model = GVC1D(cfg)
    model.load_pretrained_weight(str(ckpt_root / "32x16" / "pytorch_model.bin"))
    model = model.to(args.device).eval().half()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    log("GVC1D loaded (strict, half, frozen)")

    # I-frame codec: encode frame 0 for each clip once, then free from GPU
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
        log(f"I-frame clip={clip_names[c]} shape={tuple(enc.shape)} bpp_i={iframe_cache[c][1]:.6f}")
    # free DLF codec from GPU
    I_codec = I_codec.to("cpu")
    del I_codec
    torch.cuda.empty_cache()
    log("DLF checkpoint loaded/encoded I-frames, moved off GPU")

    metric = VideoMetric_test().to(args.device).eval()
    for p_ in metric.parameters():
        p_.requires_grad_(False)
    log("metric loaded (LPIPS/DISTS)")

    recoders = {s: Recorder(out_root, s, args.tag) for s in args.states}
    summaries = {}
    try:
        all_records = {s: [] for s in args.states}
        for c in clips:
            cname = clip_names[c]
            for qp in args.qps:
                log(f"=== clip[{c}]={cname} qp={qp} start ===")
                args._clip_name = cname
                args.qp = qp
                capture_enc = ("s2" in args.states)
                items = run_baseline_clip_qp(
                    model, args, frames_by_clip[c], iframe_cache[c][0],
                    args.frames, args.device, metric, capture_enc_tokens=capture_enc,
                )
                if "s0" in args.states:
                    all_records["s0"].extend(state0(args, model, metric, items, cname, recoders["s0"]))
                if "s1" in args.states:
                    state1(args, model, metric, items, cname, qp, recoders["s1"])
                    # state1 writes per-frame records directly; collect aggregate later
                    # load all records from file at end instead
                if "s2" in args.states:
                    all_records["s2"].extend(state_replace(args, model, metric, items, cname, qp, recoders["s2"], "enc"))
                if "s3" in args.states:
                    all_records["s3"].extend(state_replace(args, model, metric, items, cname, qp, recoders["s3"], "dec"))
                del items
                torch.cuda.empty_cache()
                log(f"=== clip[{c}]={cname} qp={qp} done ===")
    finally:
        for rec in recoders.values():
            rec.close()

    # summaries: combine in-memory records and records from jsonl (for s1)
    for s in args.states:
        recs = list(all_records[s])
        try:
            with open(recoders[s].path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if r.get("tag") == args.tag and r not in recs:
                        recs.append(r)
        except Exception:
            pass
        summ = aggregate_records(recs, s)
        extra = [r for r in recs if r.get("variant") in ("delta_stats", "ridge_fit")]
        p_sum = recoders[s].write_summary(dict(state=s, tag=args.tag, args=vars(args),
                                               aggregate=summ, extra=extra))
        log(f"summary state={s} -> {p_sum} records={len(recs)}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
