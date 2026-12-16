#!/usr/bin/env python3
"""Stage-1 codebook set predictor training + fixed-context ordering diagnostics.

- Decoder-side codebook (built by ar_build_codebook.py) in decoder token space.
- Predictor query = latent(32) + cond_x(256) + current 256 slot states
  (unrevealed mask tokens or revealed codebook tokens); KV = codebook entries.
- Stage-1 training: masked single-step prediction with random reveal ratios,
  cross-entropy over codebook labels (dense differentiable signal, no STE).
- Eval: predictor NLL/accuracy vs reveal ratio, and fixed-baseline-context
  quantized replacement diagnostics (random / hard-entropy / easy-entropy /
  hard-NLL oracle) at same replacement fraction p.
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
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from modeling.GVC1D import GVC1D
from modeling.modules import global_attention as ga_module
from evaluator import VideoMetric_test

from mask_replace.run import (
    DEFAULT_CKPT, DEFAULT_OUT, parse_int_list, log, Recorder,
    compute_metrics, decode_with_mask_transform, decoder_target_content,
    make_selection,
)
from mask_replace.finetune import load_dlf, build_test_cache
from mask_replace.finetune_big import (
    collect_files, build_items_from_files, make_cache_from_items,
    cast_item_for_decoder, MaskAdapter,
)
from mask_replace.ar_model import (
    load_codebook, quantize_tokens, quantize_with_codebook, fit_kmeans,
    entropy_from_logits, bits_from_logits, CodebookSetPredictor,
    build_predictor_inputs, rollout_set_by_set, _select_topk_per_row,
)
from mask_replace.ar_cache import load_or_build_items


def attach_ar_labels(items, model, codebook, device, role, adapter=None, batch_size=16,
                     cb_meta=None):
    """Attach codebook labels for each item.

    If adapter is given (default in new pipeline): target image tokens are
    adapter(enc_tokens) in decoder token space (the exact tokens decoder was
    fine-tuned to consume).  Otherwise fallback to decoder-native target
    cond_patch_embed(target) tokens.
    """
    decoder = model.decoder
    t0 = time.time()
    for s in range(0, len(items), batch_size):
        batch = items[s:s + batch_size]
        if adapter is not None:
            encs = [it["enc_tokens"].to(device=device, dtype=torch.float32) for it in batch]
            with torch.no_grad():
                toks = adapter(torch.cat(encs, dim=0))
                labels = quantize_with_codebook(toks, codebook, cb_meta)
            off = 0
            for it, enc in zip(batch, encs):
                n = enc.shape[0]
                if n == 1:
                    it["ar_labels"] = labels[off].detach().cpu().long()
                else:
                    it["ar_labels"] = labels[off:off + n].detach().cpu().long()
                off += n
        else:
            targets = torch.stack([it["target"] for it in batch], dim=0).to(
                device=device, dtype=torch.float32)
            with torch.no_grad():
                feat = decoder.cond_patch_embed(targets)  # [B,width,gh,gw]
                b, width, gh, gw = feat.shape
                toks = feat.reshape(b, width, gh * gw).permute(0, 2, 1).contiguous()
                labels = quantize_tokens(toks, codebook)
            for it, lab in zip(batch, labels):
                it["ar_labels"] = lab.detach().cpu().long()
        if s == 0 or (s // batch_size + 1) % 100 == 0:
            log(f"attach ar_labels {role}: {min(s+batch_size, len(items))}/{len(items)} "
                f"elapsed={time.time()-t0:.1f}s")
    log(f"{role} ar_labels attached: {len(items)} items elapsed={time.time()-t0:.1f}s")


def build_adapter_codebooks(args, train_items, adapter, codebook_sizes, out_dir,
                            device):
    """Build codebooks in decoder token space from adapter(enc_tokens) targets."""
    if not train_items:
        raise RuntimeError("no train_items to build codebook")
    rng = random.Random(args.seed)
    n_pick = min(len(train_items), args.codebook_train_items)
    sampled = rng.sample(train_items, n_pick)
    chunks = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(sampled), 64):
            batch = sampled[s:s + 64]
            enc = torch.cat([it["enc_tokens"].to(device=device, dtype=torch.float32)
                             for it in batch], dim=0)
            toks = adapter(enc)  # [B,256,1024]
            chunks.append(toks.reshape(-1, toks.shape[-1]).to(
                dtype=torch.float16, device="cpu"))
            if s == 0 or (s // 64 + 1) % 8 == 0:
                log(f"codebook target extract: {min(s+64, len(sampled))}/{len(sampled)} "
                    f"elapsed={time.time()-t0:.1f}s")
    X_cpu = torch.cat(chunks, dim=0)
    del chunks
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    if X_cpu.shape[0] > args.codebook_max_tokens:
        sel = torch.randperm(X_cpu.shape[0], generator=g)[:args.codebook_max_tokens]
        X_cpu = X_cpu[sel]
    X = X_cpu.float().to(device)
    log(f"adapter codebook target tokens={X.shape[0]} dim={X.shape[1]} "
        f"sizes={codebook_sizes}")
    out_paths = {}
    for K in codebook_sizes:
        K = int(K)
        path = out_dir / f"codebook_{args.codebook_prefix}{K}.pt"
        if path.exists() and not args.rebuild_codebook:
            cb, meta = load_codebook(str(path), device)
            log(f"reuse codebook {path} K={cb.shape[0]}")
            out_paths[K] = (path, meta)
            continue
        centroids, meta = fit_kmeans(
            X, k=K, iters=args.codebook_kmeans_iters, seed=args.seed,
            device=device, log_fn=log)
        meta.update(target="adapter_enc", init_ckpt=args.init_ckpt,
                    train_items=n_pick, tokens_used=int(X.shape[0]),
                    codebook_sizes=list(codebook_sizes))
        torch.save(dict(centroids=centroids, meta=meta), path)
        with open(out_dir / f"codebook_{args.codebook_prefix}{K}.meta.json", "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
        log(f"codebook saved {path} K={centroids.shape[0]} "
            f"recon_mse={meta['recon_mse']:.5f} rel={meta['recon_rel']:.4f}")
        out_paths[K] = (path, meta)
    return out_paths


def top_p_by_score(scores, p, largest=True):
    """Top-p selection over per-slot score [N,L] -> bool mask [N,L]."""
    n_slots = scores.shape[1]
    k = int(round(float(p) * n_slots))
    if k <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if k >= n_slots:
        return torch.ones_like(scores, dtype=torch.bool)
    idx = torch.topk(scores, k, dim=-1, largest=largest, sorted=False).indices
    sel = torch.zeros_like(scores, dtype=torch.bool)
    sel.scatter_(1, idx, True)
    return sel


def eval_predictor_stats(args, model, decoder, codebook, predictor, items, rec,
                         probe_name, max_items=128, reveal_ratios=(0.0, 0.25, 0.5, 0.75)):
    if not items:
        return []
    device = args.device
    predictor.eval()
    items = items[:max_items]
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            labels = item["ar_labels"].unsqueeze(0).to(device)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            n_slots = labels.shape[1]
            for rr in reveal_ratios:
                k = int(round(rr * n_slots))
                if k >= n_slots:
                    k = n_slots - 1
                g = torch.Generator(device="cpu").manual_seed(
                    args.seed * 100000 + i * 97 + int(rr * 1000))
                rev = torch.zeros(n_slots, dtype=torch.bool)
                if k > 0:
                    rev[torch.randperm(n_slots, generator=g)[:k]] = True
                rev = rev.unsqueeze(0).to(device)
                logits = predictor(latent, cond_x, codebook, labels=labels, revealed_mask=rev)
                masked = ~rev
                ce = F.cross_entropy(logits[masked], labels[masked]).item()
                bits = ce / math.log(2.0)
                acc = (logits[masked].argmax(dim=-1) == labels[masked]).float().mean().item()
                ent = entropy_from_logits(logits[masked]).mean().item()
                row = dict(probe=probe_name, item=i, reveal=float(rr),
                           ce_nats=ce, bits_per_token=bits, acc=acc, entropy=ent)
                rec.add(**row)
                rows.append(row)
    for rr in reveal_ratios:
        sub = [r for r in rows if r["reveal"] == float(rr)]
        if sub:
            log(f"{probe_name} reveal={rr:.2f} bits={np.mean([r['bits_per_token'] for r in sub]):.3f} "
                f"acc={np.mean([r['acc'] for r in sub]):.3f} ent={np.mean([r['entropy'] for r in sub]):.3f}")
    return rows


def eval_quantized_replacement(args, model, metric, decoder, codebook, predictor,
                               items, rec, probe_name, modes, p_values, max_items=64):
    if not items:
        return []
    device = args.device
    predictor.eval()
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = items[:max_items]
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            labels = item["ar_labels"].unsqueeze(0).to(device)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            n = labels.shape[0]
            rev_none = torch.zeros(n, n_slots, dtype=torch.bool, device=device)
            logits = predictor(latent, cond_x, codebook, labels=labels, revealed_mask=rev_none)
            ent = entropy_from_logits(logits)  # [N,L]
            nll_bits = bits_from_logits(logits, labels)  # [N,L]
            repl = (codebook.to(device=device, dtype=torch.float32)[labels]
                    + pos.unsqueeze(0)).to(dtype=dec_dtype)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            base = item.get("baseline_metrics", None)
            for pval in p_values:
                for mode in (["base"] if pval <= 0.0 else modes):
                    if pval <= 0.0:
                        pred, _ = decoder(
                            item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
                            long_term_feature=item_dec.get("long_term_feature", None),
                            stack_shape=item_dec["stack_shape"],
                        )
                    else:
                        if mode == "random":
                            sel = make_selection(n, grid, pval, seed=args.seed + 1000 + i).to(device)
                        elif mode == "hard_entropy":
                            sel = top_p_by_score(ent, pval, largest=True)
                        elif mode == "easy_entropy":
                            sel = top_p_by_score(-ent, pval, largest=True)
                        elif mode == "hard_nll":
                            sel = top_p_by_score(nll_bits, pval, largest=True)
                        elif mode == "easy_nll":
                            sel = top_p_by_score(-nll_bits, pval, largest=True)
                        else:
                            raise ValueError(f"unknown mode {mode}")

                        def tf(mask_in, sel=sel, repl=repl):
                            return torch.where(sel.unsqueeze(-1),
                                               repl.to(dtype=mask_in.dtype), mask_in)

                        pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    row = dict(probe=probe_name, select_mode=mode, item=i, p=float(pval),
                               lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                               msssim=m["msssim"])
                    if base is not None:
                        row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                                   psnr_before=base["psnr"], msssim_before=base["msssim"])
                    rec.add(**row)
                    rows.append(row)
    for mode in modes:
        for pval in p_values:
            if pval <= 0.0:
                continue
            sub = [r for r in rows if r["select_mode"] == mode and r["p"] == float(pval)]
            if sub:
                log(f"{probe_name} mode={mode} p={pval:.4f} n={len(sub)} "
                    f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                    f"dists={np.mean([r['dists'] for r in sub]):.5f}")
    return rows


def eval_set_by_set(args, model, metric, decoder, codebook, predictor, items, rec,
                    probe_name, n_steps, k_values, max_items=8):
    if not items or n_steps <= 0:
        return []
    device = args.device
    predictor.eval()
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = items[:max_items]
    rows = []
    with torch.no_grad():
        for i, item in enumerate(items):
            labels = item["ar_labels"].unsqueeze(0).to(device)
            latent, cond_x = build_predictor_inputs(decoder, item, device)
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            for kv in k_values:
                if kv < 0 or kv > n_steps:
                    continue
                cur, revealed, bits, step_recs = rollout_set_by_set(
                    predictor, latent, cond_x, codebook, labels,
                    n_steps=n_steps, k_transmit=kv)
                for sr in step_recs:
                    rec.add(probe=probe_name + "_step", item=i, k_transmit=kv, **sr)
                repl = (codebook.to(device=device, dtype=torch.float32)[cur]
                        + pos.unsqueeze(0)).to(dtype=dec_dtype)

                def tf(mask_in, repl=repl):
                    return repl.to(dtype=mask_in.dtype)

                pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                acc = (cur == labels).float().mean().item()
                n_trans = sum(sum(sr["n_filled"]) for sr in step_recs
                              if sr["action"] == "transmit_hard")
                row = dict(probe=probe_name, item=i, n_steps=n_steps,
                           k_transmit=int(kv), transmitted_tokens=int(n_trans),
                           bits_total=float(bits.mean().item()),
                           bits_per_transmitted=(float(bits.mean().item()) / max(1, n_trans)),
                           token_acc=acc, lpips=m["lpips"], dists=m["dists"],
                           psnr=m["psnr"], msssim=m["msssim"])
                base = item.get("baseline_metrics", None)
                if base is not None:
                    row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                               psnr_before=base["psnr"], msssim_before=base["msssim"])
                rec.add(**row)
                rows.append(row)
                log(f"{probe_name} K={kv}/{n_steps} bits={row['bits_total']:.1f} "
                    f"trans={n_trans} tok_acc={acc:.3f} lpips={m['lpips']:.5f} "
                    f"dists={m['dists']:.5f}")
    return rows


def eval_stage0(args, model, metric, decoder, codebooks, adapter, val_items,
                rec, eval_p, max_items=64):
    """Stage-0 quantization ceiling: fixed decoder, random replacement with
    quantized target tokens for each codebook, plus continuous adapter baseline."""
    if not val_items:
        return []
    device = args.device
    grid = decoder.grid_size
    n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    items = val_items[:max_items]
    # raw decoder-side image tokens (CPU float16 to save RAM)
    raw_tokens = []
    with torch.no_grad():
        if adapter is not None:
            for s in range(0, len(items), 16):
                batch = items[s:s + 16]
                encs = [it["enc_tokens"].to(device=device, dtype=torch.float32)
                        for it in batch]
                toks = adapter(torch.cat(encs, dim=0))
                off = 0
                for enc in encs:
                    n = enc.shape[0]
                    raw_tokens.append(toks[off:off + n].detach().to(
                        dtype=torch.float16, device="cpu"))
                    off += n
        else:
            for s in range(0, len(items), 16):
                batch = items[s:s + 16]
                targets = torch.stack([it["target"] for it in batch], dim=0).to(
                    device=device, dtype=torch.float32)
                feat = decoder.cond_patch_embed(targets)
                b, width, gh, gw = feat.shape
                toks = feat.reshape(b, width, gh * gw).permute(0, 2, 1).contiguous()
                for j in range(b):
                    raw_tokens.append(toks[j].detach().to(dtype=torch.float16, device="cpu"))
    rows = []
    with torch.no_grad():
        # base p=0 once
        for i, item in enumerate(items):
            item_dec = cast_item_for_decoder(item, dec_dtype, device)
            pred, _ = decoder(
                item_dec["z"], item_dec["cond"], fa_idx=item_dec["fa_idx"],
                long_term_feature=item_dec.get("long_term_feature", None),
                stack_shape=item_dec["stack_shape"],
            )
            m = compute_metrics(metric, item["target"], pred)
            row = dict(probe="stage0_eval", codebook="base", select_mode="base",
                       item=i, p=0.0, lpips=m["lpips"], dists=m["dists"],
                       psnr=m["psnr"], msssim=m["msssim"])
            base = item.get("baseline_metrics", None)
            if base is not None:
                row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                           psnr_before=base["psnr"], msssim_before=base["msssim"])
            rec.add(**row)
            rows.append(row)
        for cb_name, cb, cb_meta_i in codebooks:
            # labels per item
            labels_list = []
            for i in range(len(items)):
                raw = raw_tokens[i].to(device=device, dtype=torch.float32)
                labels_list.append(
                    quantize_with_codebook(raw, cb, cb_meta_i).to(dtype=torch.long))
            for i, item in enumerate(items):
                item_dec = cast_item_for_decoder(item, dec_dtype, device)
                labels = labels_list[i]
                repl = (cb[labels] + pos.unsqueeze(0)).to(dtype=dec_dtype)
                for pval in eval_p:
                    if pval <= 0.0:
                        continue
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(device)

                    def tf(mask_in, sel=sel, repl=repl):
                        return torch.where(sel.unsqueeze(-1),
                                           repl.to(dtype=mask_in.dtype), mask_in)

                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    row = dict(probe="stage0_eval", codebook=cb_name, select_mode="random",
                               item=i, p=float(pval), lpips=m["lpips"], dists=m["dists"],
                               psnr=m["psnr"], msssim=m["msssim"],
                               cb_recon_rel=float(cb_meta.get("recon_rel", -1)))
                    base = item.get("baseline_metrics", None)
                    if base is not None:
                        row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                                   psnr_before=base["psnr"], msssim_before=base["msssim"])
                    rec.add(**row)
                    rows.append(row)
            log(f"stage0 codebook={cb_name} done")
        if adapter is not None:
            for i, item in enumerate(items):
                item_dec = cast_item_for_decoder(item, dec_dtype, device)
                raw = raw_tokens[i].to(device=device, dtype=torch.float32)
                content = (raw + pos.unsqueeze(0).to(raw.dtype)).to(dtype=dec_dtype)
                for pval in eval_p:
                    if pval <= 0.0:
                        continue
                    sel = make_selection(1, grid, pval, seed=args.seed + 1000 + i).to(device)

                    def tf(mask_in, sel=sel, content=content):
                        return torch.where(sel.unsqueeze(-1),
                                           content.to(dtype=mask_in.dtype), mask_in)

                    pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                    m = compute_metrics(metric, item["target"], pred)
                    row = dict(probe="stage0_eval", codebook="adapter_continuous",
                               select_mode="random", item=i, p=float(pval),
                               lpips=m["lpips"], dists=m["dists"], psnr=m["psnr"],
                               msssim=m["msssim"])
                    base = item.get("baseline_metrics", None)
                    if base is not None:
                        row.update(lpips_before=base["lpips"], dists_before=base["dists"],
                                   psnr_before=base["psnr"], msssim_before=base["msssim"])
                    rec.add(**row)
                    rows.append(row)
            log("stage0 adapter_continuous done")
    # summary logs
    names = sorted(set(r["codebook"] for r in rows))
    for name in names:
        for pval in [0.0] + [float(v) for v in eval_p if v > 0]:
            sub = [r for r in rows if r["codebook"] == name and r["p"] == pval]
            if sub:
                log(f"stage0 cb={name} p={pval:.4f} n={len(sub)} "
                    f"lpips={np.mean([r['lpips'] for r in sub]):.5f} "
                    f"dists={np.mean([r['dists'] for r in sub]):.5f}")
    return rows


def eval_all_at_milestone(args, model, metric, decoder, codebook, predictor,
                          val_items, rec, step_tag, all_eval_rows, all_set_rows):
    if not val_items:
        return
    eval_predictor_stats(args, model, decoder, codebook, predictor,
                         val_items, rec, f"val_stats_{step_tag}",
                         max_items=args.val_stats_items)
    rows = eval_quantized_replacement(
        args, model, metric, decoder, codebook, predictor, val_items,
        rec, f"val_quant_{step_tag}", args.eval_modes,
        args.eval_p, max_items=args.val_eval_items)
    all_eval_rows.extend(rows)
    if args.eval_set_steps > 0:
        set_rows = eval_set_by_set(
            args, model, metric, decoder, codebook, predictor, val_items,
            rec, f"val_set_{step_tag}", args.eval_set_steps,
            args.eval_set_k, max_items=args.eval_set_items)
        all_set_rows.extend(set_rows)
    predictor.train()


def aggregate_rows(rows):
    out = []
    keys = sorted(set((r["probe"], r["select_mode"], r["item"], r["p"]) for r in rows))
    for probe, mode, item, pval in keys:
        sub = [r for r in rows if r["probe"] == probe and r["select_mode"] == mode
               and r["item"] == item and r["p"] == pval]
        out.append(dict(probe=probe, select_mode=mode, item=item, p=pval, n=len(sub),
                        lpips=float(np.mean([r["lpips"] for r in sub])),
                        dists=float(np.mean([r["dists"] for r in sub])),
                        psnr=float(np.mean([r["psnr"] for r in sub])),
                        msssim=float(np.mean([r["msssim"] for r in sub]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="ar1_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step100000.pt")
    p.add_argument("--codebook", default="")
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=[])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--predictor_ckpt", default="")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--stage0_eval", type=int, default=0)
    p.add_argument("--stage0_only", type=int, default=0)
    p.add_argument("--stage0_codebooks", nargs="*", default=[])
    p.add_argument("--stage0_auto_select", type=int, default=0)
    p.add_argument("--stage0_select_tol", type=float, default=0.01)
    p.add_argument("--build_codebooks", nargs="*", type=int, default=[])
    p.add_argument("--rebuild_codebook", type=int, default=0)
    p.add_argument("--codebook_train_items", type=int, default=1024)
    p.add_argument("--codebook_max_tokens", type=int, default=262144)
    p.add_argument("--codebook_kmeans_iters", type=int, default=25)
    p.add_argument("--codebook_prefix", default="adapter_k")
    p.add_argument("--stage2_steps", type=int, default=0)
    p.add_argument("--stage2_lr", type=float, default=1e-4)
    p.add_argument("--stage2_warmup_steps", type=int, default=200)
    p.add_argument("--stage2_set_steps", type=int, default=8)
    p.add_argument("--stage2_k_min", type=int, default=0)
    p.add_argument("--stage2_k_max", type=int, default=-1)
    p.add_argument("--stage2_min_tf_prob", type=float, default=0.5)
    p.add_argument("--reveal_min", type=float, default=0.0)
    p.add_argument("--reveal_max", type=float, default=0.9)
    p.add_argument("--self_layers", type=int, default=2)
    p.add_argument("--cross_layers", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_p", nargs="+", type=float,
                   default=[0.0, 0.0625, 0.125, 0.25, 0.5, 1.0])
    p.add_argument("--eval_modes", nargs="+",
                   default=["random", "hard_entropy", "easy_entropy", "hard_nll"])
    p.add_argument("--val_eval_items", type=int, default=64)
    p.add_argument("--val_stats_items", type=int, default=64)
    p.add_argument("--eval_set_steps", type=int, default=0)
    p.add_argument("--eval_set_k", nargs="+", type=int, default=[0, 4, 8])
    p.add_argument("--eval_set_items", type=int, default=8)
    p.add_argument("--eval_at_milestones", type=int, default=1)
    p.add_argument("--eval_dataset", default="HEVC_B")
    p.add_argument("--eval_clips", nargs="+", default=["0-4"])
    p.add_argument("--eval_frames", nargs="+", default=["1-4"])
    p.add_argument("--eval_qps", nargs="+", type=int, default=[0, 7])
    p.add_argument("--skip_test_eval", type=int, default=1)
    p.add_argument("--use_cache", type=int, default=1)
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

    rec = Recorder(out_root, "ar_predictor", args.tag)
    all_stage0_rows = []
    all_eval_rows = []
    all_set_rows = []
    try:
        train_files, val_files = collect_files(args)
        if args.stage0_only:
            train_items = []
            val_items = (load_or_build_items(args, val_files, "val", model, dlf,
                                             metric, rec, build_items_from_files)
                         if val_files else [])
        else:
            train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                              metric, rec, build_items_from_files)
            val_items = (load_or_build_items(args, val_files, "val", model, dlf,
                                             metric, rec, build_items_from_files)
                         if val_files else [])
        log("freeing DLF from GPU")
        dlf = dlf.to("cpu")
        del dlf
        torch.cuda.empty_cache()

        # load decoder from init ckpt and use float32 for frozen embedding + eval
        decoder = model.decoder
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        decoder.float()
        decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        log(f"loaded decoder from {args.init_ckpt} (step={ckpt.get('step', '?')})")
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        # load adapter (used for decoder-side image-token target / codebook / labels)
        adapter = None
        if "adapter_state_dict" in ckpt:
            ca = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
            adapter = MaskAdapter(
                in_dim=768, out_dim=decoder.width,
                hidden=int(ca.get("adapter_hidden", 2048)),
                grid=decoder.grid_size,
                use_conv=bool(ca.get("adapter_conv", 1)),
            ).to(args.device).float()
            adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
            adapter.eval()
            log("adapter_continuous loaded from init ckpt")
        if args.build_codebooks:
            if not train_items:
                raise RuntimeError("--build_codebooks needs train items (not stage0_only)")
            if adapter is None:
                raise RuntimeError("--build_codebooks needs adapter_state_dict in init_ckpt")
            built = build_adapter_codebooks(
                args, train_items, adapter, args.build_codebooks, out_root / "ar",
                args.device)
            built_paths = [str(built[int(K)][0]) for K in sorted(built.keys())]
        else:
            built_paths = []

        cb_paths = list(args.stage0_codebooks) if args.stage0_codebooks else (
            built_paths if built_paths else ([args.codebook] if args.codebook else []))
        cb_specs = []
        cb_path_by_name = {}
        seen = set()
        for cb_path in cb_paths:
            pth = Path(cb_path)
            if not pth.exists():
                log(f"WARN codebook missing: {cb_path}")
                continue
            cb_i, meta_i = load_codebook(str(pth), args.device)
            name = pth.stem.replace("codebook_", "")
            if name in seen:
                continue
            seen.add(name)
            cb_specs.append((name, cb_i, meta_i))
            cb_path_by_name[name] = str(pth)
            log(f"codebook {name}: K={cb_i.shape[0]} "
                f"recon_rel={meta_i.get('recon_rel', meta_i.get('meta', {}).get('recon_rel', -1))}")

        selected_codebook = None
        selected_meta = None
        if args.stage0_eval or args.stage0_only:
            if not cb_specs:
                raise RuntimeError("no codebooks available for stage0 eval")
            all_stage0_rows = eval_stage0(
                args, model, metric, decoder, cb_specs, adapter, val_items, rec,
                args.eval_p, max_items=args.val_eval_items)
            if args.stage0_only:
                ga_module._HAS_FLASH_ATTN = old_flash
                sp = out_root / "results" / f"ar_{args.tag}.summary.json"
                with open(sp, "w", encoding="utf-8") as f:
                    json.dump(dict(args=vars(args), stage0_rows=all_stage0_rows,
                                   eval_rows=[], set_rows=[]),
                              f, indent=2, ensure_ascii=False, default=str)
                log(f"summary -> {sp}")
                log("AR STAGE0 ONLY DONE")
                return
            if args.stage0_auto_select and cb_specs:
                cont_rows = [r for r in all_stage0_rows
                             if r["codebook"] == "adapter_continuous"]
                p_pos = [float(v) for v in args.eval_p if v > 0]

                def cb_score(name):
                    vals = []
                    for pval in p_pos:
                        cr = [r for r in all_stage0_rows
                              if r["codebook"] == name and r["p"] == pval]
                        if not cr:
                            continue
                        lp = float(np.mean([r["lpips"] for r in cr]))
                        di = float(np.mean([r["dists"] for r in cr]))
                        cnt = [r for r in cont_rows if r["p"] == pval]
                        if cnt:
                            clp = float(np.mean([r["lpips"] for r in cnt]))
                            cdi = float(np.mean([r["dists"] for r in cnt]))
                            vals.extend([lp / clp - 1.0, di / cdi - 1.0])
                        else:
                            vals.extend([lp, di])
                    return float(np.mean(vals)) if vals else 1e9

                scores = {name: cb_score(name) for name, _, _ in cb_specs}
                best = min(scores.values())
                chosen = None
                for name, cb_i, meta_i in sorted(cb_specs,
                                                  key=lambda x: int(x[1].shape[0])):
                    if scores[name] <= best + args.stage0_select_tol:
                        chosen = (name, cb_i, meta_i)
                        break
                if chosen is None:
                    chosen = min(cb_specs, key=lambda x: scores[x[0]])
                selected_name, selected_codebook, selected_meta = chosen
                args.codebook = cb_path_by_name[selected_name]
                log(f"stage0 auto-select scores={scores} best={best:.4f} "
                    f"chosen={selected_name} tol={args.stage0_select_tol}")
            elif args.codebook and args.codebook in cb_path_by_name.values():
                for name, cb_i, meta_i in cb_specs:
                    if cb_path_by_name[name] == args.codebook:
                        selected_codebook, selected_meta = cb_i, meta_i
                        break

        if selected_codebook is None:
            if not args.codebook:
                if built_paths:
                    args.codebook = built_paths[0]
                elif cb_specs:
                    args.codebook = cb_path_by_name[cb_specs[0][0]]
            if not args.codebook or not Path(args.codebook).exists():
                raise FileNotFoundError(f"codebook not found: {args.codebook}")
            codebook, cb_meta = load_codebook(args.codebook, args.device)
        else:
            codebook, cb_meta = selected_codebook, selected_meta
        log(f"using codebook: {args.codebook} K={codebook.shape[0]} dim={codebook.shape[1]}")

        attach_ar_labels(train_items, model, codebook, args.device, "train",
                         adapter=adapter, cb_meta=cb_meta)
        attach_ar_labels(val_items, model, codebook, args.device, "val",
                         adapter=adapter, cb_meta=cb_meta)

        predictor = CodebookSetPredictor(
            width=decoder.width, n_slots=decoder.grid_size ** 2,
            n_latent=decoder.num_latent_tokens,
            codebook_size=codebook.shape[0],
            n_self_layers=args.self_layers, n_cross_layers=args.cross_layers,
            n_heads=args.heads, mlp_ratio=args.mlp_ratio,
        ).to(args.device).float()
        predictor.init_from_decoder(
            decoder.positional_embedding[1:1 + decoder.grid_size ** 2],
            decoder.mask_token[0],
        )
        if args.predictor_ckpt:
            pck = torch.load(args.predictor_ckpt, map_location="cpu")
            predictor.load_state_dict(pck["predictor_state_dict"], strict=True)
            log(f"loaded predictor ckpt {args.predictor_ckpt} "
                f"(step={pck.get('step', '?')})")
        n_pred = sum(q.numel() for q in predictor.parameters())
        log(f"predictor params={n_pred/1e6:.2f}M K={codebook.shape[0]} "
            f"layers=self{args.self_layers}/cross{args.cross_layers}")

        def make_lr_lambda(total_steps, warmup_steps):
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return lr_lambda

        # ---------------- Stage 1: masked single-step prediction ----------------
        if args.steps > 0:
            predictor.train()
            opt = torch.optim.AdamW(predictor.parameters(), lr=args.lr,
                                    weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, make_lr_lambda(args.steps, args.warmup_steps))
            milestones = sorted(set([max(1, args.steps // 4), max(1, args.steps // 2), args.steps]))
            log(f"stage1 start steps={args.steps} milestones={milestones} "
                f"N_train={len(train_items)} N_val={len(val_items)} "
                f"reveal=[{args.reveal_min},{args.reveal_max}]")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.steps + 1):
                it = random.choice(train_items)
                labels = it["ar_labels"].unsqueeze(0).to(args.device)
                n_slots = labels.shape[1]
                p_rev = random.uniform(args.reveal_min, args.reveal_max)
                k_rev = int(round(p_rev * n_slots))
                k_rev = max(0, min(n_slots - 1, k_rev))
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100000 + step)
                rev = torch.zeros(n_slots, dtype=torch.bool)
                if k_rev > 0:
                    rev[torch.randperm(n_slots, generator=g)[:k_rev]] = True
                rev = rev.unsqueeze(0).to(args.device)
                with torch.no_grad():
                    latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                logits = predictor(latent, cond_x, codebook, labels=labels, revealed_mask=rev)
                masked = ~rev
                loss = F.cross_entropy(logits[masked], labels[masked])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt.step()
                sched.step()
                lv = float(loss.detach().item())
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    with torch.no_grad():
                        acc = (logits[masked].argmax(dim=-1) == labels[masked]).float().mean().item()
                        ent = entropy_from_logits(logits[masked]).mean().item()
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s1 step {step}/{args.steps} ce={lv:.4f} avg{min(args.log_every, step)}={recent:.4f} "
                        f"bits/tok={lv/math.log(2):.3f} acc={acc:.3f} ent={ent:.3f} "
                        f"reveal={k_rev/n_slots:.2f} lr={opt.param_groups[0]['lr']:.2e} "
                        f"grad={gn:.3f} mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="stage1_step", step=step, ce=lv, ce_avg=recent,
                            bits_per_token=lv / math.log(2.0), acc=acc, entropy=ent,
                            reveal_frac=k_rev / n_slots, lr=opt.param_groups[0]["lr"],
                            grad_norm=gn, mem_gb=mem, elapsed_s=time.time() - t0)
                if step in milestones:
                    ckpt_path = out_root / "ar" / f"predictor_{args.tag}_s1_step{step}.pt"
                    torch.save(dict(step=step,
                                    predictor_state_dict={k: v.detach().cpu()
                                                          for k, v in predictor.state_dict().items()},
                                    args=vars(args), codebook=args.codebook), ckpt_path)
                    log(f"s1 milestone ckpt saved {ckpt_path}")
                    rec.add(probe="s1_milestone_ckpt", step=step, path=str(ckpt_path))
                    if args.eval_at_milestones and val_items:
                        eval_all_at_milestone(args, model, metric, decoder, codebook, predictor,
                                              val_items, rec, f"s1step{step}",
                                              all_eval_rows, all_set_rows)

        # ---------------- Stage 2: set-by-set rollout training ----------------
        if args.stage2_steps > 0:
            predictor.train()
            opt2 = torch.optim.AdamW(predictor.parameters(), lr=args.stage2_lr,
                                     weight_decay=args.weight_decay)
            sched2 = torch.optim.lr_scheduler.LambdaLR(
                opt2, make_lr_lambda(args.stage2_steps, args.stage2_warmup_steps))
            milestones2 = sorted(set([
                max(1, args.stage2_steps // 4),
                max(1, args.stage2_steps // 2),
                args.stage2_steps,
            ]))
            n_steps = args.stage2_set_steps
            log(f"stage2 start steps={args.stage2_steps} milestones={milestones2} "
                f"set_steps={n_steps} k_range=[{args.stage2_k_min},{args.stage2_k_max}] "
                f"min_tf={args.stage2_min_tf_prob}")
            loss_hist = []
            t0 = time.time()
            for step in range(1, args.stage2_steps + 1):
                it = random.choice(train_items)
                labels = it["ar_labels"].unsqueeze(0).to(args.device)
                n_slots = labels.shape[1]
                with torch.no_grad():
                    latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                kmax = n_steps if args.stage2_k_max < 0 else min(n_steps, args.stage2_k_max)
                kmin = max(0, min(kmax, args.stage2_k_min))
                k_transmit = random.randint(kmin, kmax)
                tf_prob = 1.0 - (1.0 - args.stage2_min_tf_prob) * min(
                    1.0, float(step) / float(max(1, args.stage2_steps)))
                opt2.zero_grad(set_to_none=True)
                cur_labels = torch.zeros_like(labels)
                revealed = torch.zeros(labels.shape, dtype=torch.bool, device=args.device)
                steps_left = n_steps
                total_ce_raw = 0.0
                total_count = 0
                total_correct = 0
                for t in range(n_steps):
                    remaining = ~revealed
                    rem_count = remaining.sum(dim=-1)
                    if int(rem_count.max().item()) == 0:
                        break
                    logits = predictor(latent, cond_x, codebook,
                                       labels=cur_labels, revealed_mask=revealed)
                    with torch.no_grad():
                        ent = entropy_from_logits(logits)
                        k_rows = torch.clamp(
                            torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                        if t < k_transmit:
                            score = ent.masked_fill(~remaining, -1e9)
                        else:
                            score = (-ent).masked_fill(~remaining, -1e9)
                        sel = _select_topk_per_row(score, remaining, k_rows)
                    ce_raw = F.cross_entropy(logits[sel], labels[sel], reduction="sum")
                    total_ce_raw += float(ce_raw.detach().item())
                    total_count += int(sel.sum().item())
                    with torch.no_grad():
                        total_correct += int((logits[sel].detach().argmax(dim=-1)
                                              == labels[sel]).sum().item())
                        pred = logits.argmax(dim=-1)
                        if t < k_transmit:
                            next_lab = labels
                        elif tf_prob >= 1.0:
                            next_lab = labels
                        elif tf_prob <= 0.0:
                            next_lab = pred
                        else:
                            use_gt = torch.rand(labels.shape, device=args.device) < tf_prob
                            next_lab = torch.where(use_gt, labels, pred)
                        cur_labels = torch.where(sel, next_lab, cur_labels)
                        revealed = revealed | sel
                    (ce_raw / float(n_slots)).backward()
                    steps_left -= 1
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt2.step()
                sched2.step()
                lv = total_ce_raw / float(max(1, total_count))
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.stage2_steps or step in milestones2:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    acc = float(total_correct) / float(max(1, total_count))
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s2 step {step}/{args.stage2_steps} ce={lv:.4f} "
                        f"avg{min(args.log_every, step)}={recent:.4f} "
                        f"bits/tok={lv/math.log(2):.3f} acc={acc:.3f} "
                        f"K={k_transmit}/{n_steps} tf={tf_prob:.2f} "
                        f"lr={opt2.param_groups[0]['lr']:.2e} grad={gn:.3f} "
                        f"mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="stage2_step", step=step, ce=lv, ce_avg=recent,
                            bits_per_token=lv / math.log(2.0), acc=acc,
                            k_transmit=k_transmit, n_steps=n_steps, tf_prob=tf_prob,
                            lr=opt2.param_groups[0]["lr"], grad_norm=gn,
                            mem_gb=mem, elapsed_s=time.time() - t0)
                if step in milestones2:
                    ckpt_path = out_root / "ar" / f"predictor_{args.tag}_s2_step{step}.pt"
                    torch.save(dict(step=step,
                                    predictor_state_dict={k: v.detach().cpu()
                                                          for k, v in predictor.state_dict().items()},
                                    args=vars(args), codebook=args.codebook), ckpt_path)
                    log(f"s2 milestone ckpt saved {ckpt_path}")
                    rec.add(probe="s2_milestone_ckpt", step=step, path=str(ckpt_path))
                    if args.eval_at_milestones and val_items:
                        eval_all_at_milestone(args, model, metric, decoder, codebook, predictor,
                                              val_items, rec, f"s2step{step}",
                                              all_eval_rows, all_set_rows)

        ga_module._HAS_FLASH_ATTN = old_flash
        sp = out_root / "results" / f"ar_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), stage0_rows=all_stage0_rows,
                           eval_rows=aggregate_rows(all_eval_rows),
                           set_rows=all_set_rows),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
    finally:
        rec.close()
    log("AR TRAIN ALL DONE")


if __name__ == "__main__":
    main()
