#!/usr/bin/env python3
"""Stage 0b (VP-VAE): decoupled perturbation training + offline k-means codebook.

Uses the official VP-VAE VectorPerturbation module (vendored under
mask_replace/third_party/vp_vae; only torch.compile -> eager local patch).
Adapter is frozen; learnable PCA-whitened residual-MLP projections P/Q
(1024 <-> d, default d=16); decoder trained with progressive set-by-set mask
token replacement and distribution-consistent MH latent perturbations.
No online codebook: at milestones/end we compile the codebook offline from
the official samples queue (SamplesKMeans) and evaluate quantized val curves.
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
import torch.nn as nn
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
    MaskAdapter, collect_files, build_items_from_files, cast_item_for_decoder,
)
from mask_replace.ar_model import (
    VQEncoderProj, VQDecoderProj, quantize_tokens, fit_kmeans,
)
from mask_replace.third_party.vp_vae.vp import VectorPerturbation
from mask_replace.ar_cache import load_or_build_items


def sample_adapter_tokens(args, train_items, adapter, device):
    rng = random.Random(args.seed)
    n_pick = min(len(train_items), args.pca_train_items)
    sampled = rng.sample(train_items, n_pick)
    chunks = []
    with torch.no_grad():
        for s in range(0, len(sampled), 64):
            batch = sampled[s:s + 64]
            enc = torch.cat([it["enc_tokens"].to(device=device, dtype=torch.float32)
                             for it in batch], dim=0)
            toks = adapter(enc)
            chunks.append(toks.reshape(-1, toks.shape[-1]).to(
                dtype=torch.float16, device="cpu"))
    X_cpu = torch.cat(chunks, dim=0)
    del chunks
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if X_cpu.shape[0] > args.pca_max_tokens:
        sel = torch.randperm(X_cpu.shape[0], generator=g)[:args.pca_max_tokens]
        X_cpu = X_cpu[sel]
    return X_cpu.float().to(device)


def sample_progressive_mask(args, n_slots, step):
    n_sets = max(1, args.vq_set_steps)
    r = random.random()
    p0, p1 = args.vq_p0_prob, args.vq_p1_prob
    if r < p0:
        t = 0
    elif r < p0 + p1:
        t = n_sets
    else:
        t = random.randint(1, n_sets - 1) if n_sets >= 2 else n_sets
    k = int(round(float(t) * n_slots / float(n_sets)))
    k = max(0, min(n_slots, k))
    g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + step)
    sel = torch.zeros(n_slots, dtype=torch.bool)
    if k > 0:
        sel[torch.randperm(n_slots, generator=g)[:k]] = True
    return sel.unsqueeze(0), t, k


def compile_codebook_fast(vp, args):
    """Offline k-means codebook from VP samples queue using fast Lloyd kmeans.

    Same algorithm as VP-VAE §3.2.4 (k-means on collected latents), but avoids
    official SamplesKMeans kmeans++ O(K*|S|) cost at K=16384 by subsampling
    queue tokens and using fit_kmeans.
    """
    t0 = time.time()
    q = vp.samples_queue.samples
    m = q.shape[0]
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    max_tok = int(getattr(args, "codebook_kmeans_tokens", 262144))
    if m > max_tok:
        idx = torch.randperm(m, generator=g)[:max_tok].to(q.device)
        x = q[idx].float()
    else:
        x = q.float()
    cent, meta = fit_kmeans(
        x, k=args.codebook_size, iters=int(getattr(args, "codebook_kmeans_iters", 25)),
        seed=args.seed, device=args.device, log_fn=log)
    cb = cent.to(device=vp.codebook.device, dtype=vp.codebook.dtype)
    with torch.no_grad():
        vp.codebook.copy_(cb)
        vp.codebook_2.copy_((cb * cb).sum(dim=1)[None, :])
        vp._compiled = True
    log(f"fast offline kmeans codebook: K={cb.shape[0]} tokens_used={x.shape[0]} "
        f"recon_rel={meta.get('recon_rel', -1):.4f} time={time.time()-t0:.1f}s")
    return meta


def eval_vp(args, model, metric, decoder, adapter, proj_enc, proj_dec, vp,
            val_items, rec, probe_name, p_values, max_items=64):
    if not val_items:
        return []
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = val_items[:max_items]
    was_training = vp.training
    compile_codebook_fast(vp, args)
    t_compile = time.time()
    vp.eval()
    log(f"{probe_name}: vp.eval ready in {time.time()-t_compile:.1f}s")
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            enc = item["enc_tokens"].to(device=device, dtype=torch.float32)
            x_tok = adapter(enc)  # [N,256,1024]
            z_tok = proj_enc(x_tok)  # [N,256,d]
            q_feat, indices, info_e = vp(z_tok, update_probability=0.0)
            q_dec = proj_dec(q_feat)  # [N,256,1024]
            tok_mse = float(((x_tok - q_dec) ** 2).mean().item())
            xt_flat = x_tok.reshape(-1, x_tok.shape[-1])
            tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
            with torch.no_grad():
                cb = vp.codebook
                q_raw = cb[indices]
                z_mse = float(((z_tok - q_raw) ** 2).mean().item())
                z_flat = z_tok.reshape(-1, z_tok.shape[-1])
                z_var = float(z_flat.var(dim=0).mean().item()) + 1e-12
                counts = torch.bincount(indices.reshape(-1),
                                        minlength=cb.shape[0]).float()
                active = int((counts > 0).sum().item())
                p_nz = counts[counts > 0]
                p_nz = p_nz / p_nz.sum().clamp_min(1.0)
                ppl = float(torch.exp(-(p_nz * p_nz.log()).sum()).item())
            repl = (q_dec + pos.unsqueeze(0)).to(dtype=dec_dtype)
            base = item.get("baseline_metrics", None)
            for pval in p_values:
                if pval <= 0.0:
                    pred, _ = decoder(
                        item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
                        long_term_feature=item_dec.get("long_term_feature", None),
                        stack_shape=item_dec["stack_shape"],
                    )
                else:
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(device)

                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1),
                                           repl.to(dtype=mask_in.dtype), mask_in)

                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                row = dict(probe=probe_name, variant="quantized", item=i, p=float(pval),
                           lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                           msssim=m["msssim"], tok_rel=tok_mse / tok_var,
                           z_rel=z_mse / z_var, active=active, ppl=ppl)
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                               psnr_before=base["psnr"], msssim_before=base["msssim"])
                rec.add(**row)
                rows.append(row)
            # continuous decoder reference (current adapter + decoder, no quant)
            cont = (x_tok + pos.unsqueeze(0)).to(dtype=dec_dtype)

            def tf_cont(mask_in, cont=cont):
                return cont.to(dtype=mask_in.dtype)

            pred, _ = decode_with_mask_transform(model, item_dec, device, tf_cont)
            m = compute_metrics(metric, item["target"], pred)
            row = dict(probe=probe_name, variant="continuous_p1", item=i, p=1.0,
                       lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                       msssim=m["msssim"], tok_rel=0.0, z_rel=0.0,
                       active=active, ppl=ppl)
            if base is not None:
                row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                           psnr_before=base["psnr"], msssim_before=base["msssim"])
            rec.add(**row)
            rows.append(row)
    for variant in ("quantized", "continuous_p1"):
        for pval in ([1.0] if variant == "continuous_p1"
                     else [float(v) for v in p_values]):
            sub = [r for r in rows if r["variant"] == variant and r["p"] == pval]
            if sub:
                log(f"{probe_name} {variant} p={pval:.4f} n={len(sub)} "
                    f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                    f"dists={np.mean([r['dists'] for r in sub]):.5f} "
                    f"tok_rel={np.mean([r.get('tok_rel', 0) for r in sub]):.4f} "
                    f"z_rel={np.mean([r.get('z_rel', 0) for r in sub]):.4f} "
                    f"act={np.mean([r.get('active', 0) for r in sub]):.0f} "
                    f"ppl={np.mean([r.get('ppl', 0) for r in sub]):.0f}")
    if was_training:
        vp.train()
    return rows


def aggregate_rows(rows):
    out = []
    keys = sorted(set((r["probe"], r["variant"], r["item"], r["p"]) for r in rows))
    for probe, variant, item, pval in keys:
        sub = [r for r in rows if r["probe"] == probe and r["variant"] == variant
               and r["item"] == item and r["p"] == pval]
        out.append(dict(probe=probe, variant=variant, item=item, p=pval, n=len(sub),
                        lpips=float(np.mean([r["lpips"] for r in sub])),
                        dists=float(np.mean([r["dists"] for r in sub])),
                        psnr=float(np.mean([r["psnr"] for r in sub])),
                        msssim=float(np.mean([r["msssim"] for r in sub])),
                        tok_rel=float(np.mean([r.get("tok_rel", 0) for r in sub])),
                        z_rel=float(np.mean([r.get("z_rel", 0) for r in sub])),
                        active=float(np.mean([r.get("active", 0) for r in sub])),
                        ppl=float(np.mean([r.get("ppl", 0) for r in sub]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="vp_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    # projection / VP-VAE
    p.add_argument("--vq_dim", type=int, default=16)
    p.add_argument("--proj_hidden", type=int, default=1024)
    p.add_argument("--pca_train_items", type=int, default=1024)
    p.add_argument("--pca_max_tokens", type=int, default=262144)
    p.add_argument("--codebook_size", type=int, default=4096)
    p.add_argument("--vp_eta", type=float, default=1.0)
    p.add_argument("--vp_cluster_size_rate", type=float, default=16.0)
    p.add_argument("--vp_k4nn", type=int, default=8)
    p.add_argument("--vp_vector_norm", default="none-var")
    p.add_argument("--vp_chunk_size", type=int, default=128)
    p.add_argument("--vp_update_prob", type=float, default=1.0)
    p.add_argument("--codebook_kmeans_iters", type=int, default=25)
    p.add_argument("--codebook_kmeans_tokens", type=int, default=262144)
    # training
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr_decoder", type=float, default=1e-5)
    p.add_argument("--lr_proj", type=float, default=5e-5)
    p.add_argument("--freeze_adapter", type=int, default=1)
    p.add_argument("--norm_weight", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--vq_set_steps", type=int, default=8)
    p.add_argument("--vq_p0_prob", type=float, default=0.15)
    p.add_argument("--vq_p1_prob", type=float, default=0.25)
    p.add_argument("--loss", default="lpips_dists", choices=["lpips_dists", "mse"])
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--val_eval_items", type=int, default=64)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    p.add_argument("--use_cache", type=int, default=1)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    args.device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    log(f"args: {vars(args)}")

    out_root = Path(args.out_root)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    (out_root / "ar").mkdir(parents=True, exist_ok=True)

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
    log("GVC1D + metric + DLF loaded")

    rec = Recorder(out_root, "ar_vp", args.tag)
    all_eval_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                          metric, rec, build_items_from_files)
        val_items = (load_or_build_items(args, val_files, "val", model, dlf,
                                         metric, rec, build_items_from_files)
                     if val_files else [])
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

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
        log(f"loaded decoder+adapter from {args.init_ckpt} "
            f"(step={ckpt.get('step', '?')})")
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        # PCA-whitened projection init P:1024->d, Q:d->1024 (zero-init residual MLP)
        width = decoder.width
        vq_dim = min(int(args.vq_dim), width)
        X = sample_adapter_tokens(args, train_items, adapter, args.device)
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        cov = (Xc.T @ Xc) / float(X.shape[0])
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        V = evecs[:, order[:vq_dim]].contiguous()  # [width, d]
        explained = float(evals[:vq_dim].clamp_min(0).sum().item() /
                          evals.clamp_min(0).sum().item())
        stds = evals[:vq_dim].clamp_min(1e-8).sqrt()  # [d]
        enc_w = (V / stds.unsqueeze(0)).T.contiguous()  # whitened P
        enc_b = -(enc_w @ mu.squeeze(0))
        dec_w = (V * stds.unsqueeze(0)).contiguous()
        dec_b = mu.squeeze(0).clone()
        proj_enc = VQEncoderProj(width, vq_dim, args.proj_hidden).to(args.device).float()
        proj_dec = VQDecoderProj(vq_dim, width, args.proj_hidden).to(args.device).float()
        with torch.no_grad():
            proj_enc.base.weight.copy_(enc_w)
            proj_enc.base.bias.copy_(enc_b)
            proj_dec.base.weight.copy_(dec_w)
            proj_dec.base.bias.copy_(dec_b)
            Z = proj_enc(X)
            zvar = float(Z.var(dim=0).mean().item())
            zmean = float(Z.mean().item())
        log(f"VP-VAE projection: 1024 -> d={vq_dim} (whitened PCA explained={explained:.4f}, "
            f"z mean={zmean:.3f} var={zvar:.3f})")
        del X, Xc, Z
        torch.cuda.empty_cache()
        proj_enc.requires_grad_(True)
        proj_dec.requires_grad_(True)

        vp = VectorPerturbation(
            codebook_dim=vq_dim, codebook_size=args.codebook_size,
            eta=args.vp_eta, cluster_size_rate=args.vp_cluster_size_rate,
            k4nn=args.vp_k4nn, vector_norm=args.vp_vector_norm,
            chunk_size=args.vp_chunk_size,
        ).to(args.device)
        log(f"VectorPerturbation initialized: {vp} queue={vp.samples_queue.len} "
            f"sample_per_cluster={vp.sample_num_per_cluster}")

        decoder.requires_grad_(True)
        if args.freeze_adapter:
            adapter.requires_grad_(False)
        else:
            adapter.requires_grad_(True)
        opt = torch.optim.AdamW([
            {"params": decoder.parameters(), "lr": args.lr_decoder},
            {"params": proj_enc.parameters(), "lr": args.lr_proj},
            {"params": proj_dec.parameters(), "lr": args.lr_proj},
        ], weight_decay=args.weight_decay)

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        milestones = sorted(set([max(1, args.steps // 4),
                                 max(1, args.steps // 2), args.steps]))
        log(f"vp train start steps={args.steps} milestones={milestones} "
            f"N_train={len(train_items)} N_val={len(val_items)} K={args.codebook_size} d={vq_dim} "
            f"set_steps={args.vq_set_steps} p0={args.vq_p0_prob} p1={args.vq_p1_prob} "
            f"norm_w={args.norm_weight} update_prob={args.vp_update_prob} "
            f"freeze_adapter={args.freeze_adapter}")

        def proj_meta():
            return dict(
                type="mlp_res", in_dim=int(width), vq_dim=int(vq_dim),
                hidden=int(args.proj_hidden),
                enc_state_dict={k: v.detach().cpu().float()
                                for k, v in proj_enc.state_dict().items()},
                dec_state_dict={k: v.detach().cpu().float()
                                for k, v in proj_dec.state_dict().items()},
            )

        def save_vp_ckpt(path, step):
            torch.save(dict(
                step=step,
                decoder_state_dict={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                adapter_state_dict={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                proj_enc_state_dict={k: v.detach().cpu() for k, v in proj_enc.state_dict().items()},
                proj_dec_state_dict={k: v.detach().cpu() for k, v in proj_dec.state_dict().items()},
                vp_state_dict={k: (v.detach().cpu() if torch.is_tensor(v) else v)
                               for k, v in vp.state_dict().items()},
                args=vars(args),
            ), path)

        def save_codebook_file(path):
            with torch.no_grad():
                raw = vp.codebook.detach().cpu().float()  # [K,d]
                proj_centroids = proj_dec(vp.codebook.to(args.device)).detach().cpu().float()
            meta = dict(k=int(raw.shape[0]), vq_dim=int(vq_dim), dim=int(width),
                        target="vp_adapter_proj_enc",
                        vp_tag=args.tag, init_ckpt=args.init_ckpt,
                        eta=args.vp_eta, cluster_size_rate=args.vp_cluster_size_rate,
                        k4nn=args.vp_k4nn, vector_norm=args.vp_vector_norm,
                        update_prob=args.vp_update_prob)
            torch.save(dict(
                centroids=proj_centroids,
                raw_centroids=raw,
                projection=proj_meta(),
                meta=meta,
            ), path)
            with open(path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

        loss_hist = []
        t0 = time.time()
        grid = decoder.grid_size
        n_slots = grid * grid
        for step in range(1, args.steps + 1):
            it = random.choice(train_items)
            enc = it["enc_tokens"].to(args.device, dtype=torch.float32)
            if args.freeze_adapter:
                with torch.no_grad():
                    x_tok = adapter(enc)
            else:
                x_tok = adapter(enc)
            z_e = proj_enc(x_tok)
            q_feat, _, info = vp(z_e, update_probability=args.vp_update_prob)
            q_dec = proj_dec(q_feat)
            codebook_mse = 0.0
            tok_mse = float(((x_tok.detach() - q_dec.detach()) ** 2).mean().item())
            xt_flat = x_tok.detach().reshape(-1, x_tok.shape[-1])
            tok_var = float(xt_flat.var(dim=0).mean().item()) + 1e-12
            zt_flat = z_e.detach().reshape(-1, z_e.shape[-1])
            z_var = float(zt_flat.var(dim=0).mean().item()) + 1e-12
            norm_loss = info["norm_loss"]
            norm_info = info.get("norm_info", {})
            p_accept = float(info.get("p_accept_prob", torch.tensor(0.0)))

            sel_cpu, t_set, k_rep = sample_progressive_mask(args, n_slots, step)
            sel = sel_cpu.to(args.device).unsqueeze(-1)
            pos_live = decoder.positional_embedding[1:1 + n_slots]
            repl = (q_dec + pos_live.unsqueeze(0)).to(dtype=torch.float32)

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
            rec_loss = opt_loss(metric, it["target"], pred, args.loss)
            loss = rec_loss + args.norm_weight * norm_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()

            def _gn(params):
                tot = 0.0
                for qq in params:
                    if qq.grad is not None:
                        tot += float(qq.grad.detach().float().pow(2).sum().item())
                return math.sqrt(tot)

            gn_d = _gn(decoder.parameters())
            gn_p = _gn(list(proj_enc.parameters()) + list(proj_dec.parameters()))
            torch.nn.utils.clip_grad_norm_(
                list(decoder.parameters()) + list(proj_enc.parameters()) +
                list(proj_dec.parameters()), 1.0)
            opt.step()
            sched.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                zmean = float(norm_info.get("mean", torch.tensor(0)).mean().item()) \
                    if "mean" in norm_info else 0.0
                zvar_n = float(norm_info.get("variance", torch.tensor(0)).mean().item()) \
                    if "variance" in norm_info else 0.0
                log(f"vp step {step}/{args.steps} loss={lv:.4f} "
                    f"avg{min(args.log_every, step)}={recent:.4f} "
                    f"rec={float(rec_loss.detach()):.4f} nloss={float(norm_loss.detach()):.4f} "
                    f"acc={p_accept:.3f} zmean={zmean:.3f} zvar={zvar_n:.3f} "
                    f"tok_rel={tok_mse/tok_var:.4f} set={t_set}/{args.vq_set_steps} "
                    f"frac={k_rep/n_slots:.3f} lr_d={opt.param_groups[0]['lr']:.2e} "
                    f"gd={gn_d:.2f} gp={gn_p:.2f} mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                rec.add(probe="vp_train_step", step=step, loss=lv, loss_avg=recent,
                        rec_loss=float(rec_loss.detach()),
                        norm_loss=float(norm_loss.detach()),
                        p_accept=p_accept, z_mean=zmean, z_var=zvar_n,
                        tok_rel=tok_mse / tok_var, set_step=int(t_set),
                        replaced_frac=k_rep / n_slots,
                        lr_decoder=opt.param_groups[0]["lr"],
                        grad_decoder=gn_d, grad_proj=gn_p,
                        mem_gb=mem, elapsed_s=time.time() - t0)
            if step in milestones:
                if args.eval_at_milestones and val_items:
                    rows = eval_vp(args, model, metric, decoder, adapter, proj_enc,
                                   proj_dec, vp, val_items, rec,
                                   f"vp_val_step{step}", args.eval_p,
                                   max_items=args.val_eval_items)
                    all_eval_rows.extend(rows)
                    decoder.train()
                    proj_enc.train()
                    proj_dec.train()
                    vp.train()
                else:
                    compile_codebook_fast(vp, args)
                    vp.eval()
                    vp.train()
                cb_path = (out_root / "ar" /
                           f"codebook_vp_k{args.codebook_size}_d{vq_dim}_{args.tag}.pt")
                save_codebook_file(cb_path)
                ckpt_path = out_root / "ar" / f"vp_{args.tag}_step{step}.pt"
                save_vp_ckpt(ckpt_path, step)
                log(f"vp milestone ckpt saved {ckpt_path}; codebook -> {cb_path}")
                rec.add(probe="milestone_ckpt", step=step, path=str(ckpt_path),
                        codebook_path=str(cb_path))

        sp = out_root / "results" / f"ar_vp_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=aggregate_rows(all_eval_rows)),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("AR VP TRAIN DONE")


if __name__ == "__main__":
    main()
