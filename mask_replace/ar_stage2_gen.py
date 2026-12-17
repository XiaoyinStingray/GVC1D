#!/usr/bin/env python3
"""Stage2 continuous token generator for easy slots (mask-prior residual).

Frozen: QADA decoder/adapter, PCA/entropy tables, Stage1/2 predictor (hard
selection + probability coding). Trainable: lightweight TokenGenerator taking
predictor slot hidden states -> 1024-d residual added to the decoder's mask slot
content for unrevealed (easy) slots. Zero-init last layer => starts exactly at
mask-fill. Loss = LPIPS + DISTS through frozen decoder.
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
    decode_with_mask_transform,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder, build_items_from_files,
)
from mask_replace.ar_cache import load_or_build_items
from mask_replace.ar_model import build_predictor_inputs, _select_topk_per_row
from mask_replace.ar_scalar_train import ScalarSetPredictor, precompute_q


class TokenGenerator(nn.Module):
    def __init__(self, width=1024, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h):
        return self.net(h)


@torch.no_grad()
def select_hard_context(predictor, latent, cond_x, q_gt, xq_gt, k_transmit, n_steps,
                        n_slots, width):
    """Run K hard selection sets (predictor frozen), return revealed mask,
    hard-token bits, context features and final predictor hidden for all slots."""
    device = latent.device
    cur_x = torch.zeros(1, n_slots, width, device=device, dtype=torch.float32)
    revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=device)
    total_bits = 0.0
    steps_left = n_steps
    for t in range(k_transmit):
        remaining = ~revealed
        rem_count = remaining.sum(dim=-1)
        if int(rem_count.max().item()) == 0:
            break
        logits, _ = predictor.forward_with_slots(latent, cond_x, cur_x, revealed, return_hidden=True)
        bits, ent = predictor.nll_entropy_bits(logits, q_gt)
        k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
        score = ent.masked_fill(~remaining, -1e9)
        sel = _select_topk_per_row(score, remaining, k_rows)
        total_bits += float(bits[sel].sum().item())
        cur_x = torch.where(sel.unsqueeze(-1), xq_gt, cur_x)
        revealed = revealed | sel
        steps_left -= 1
    logits, h = predictor.forward_with_slots(latent, cond_x, cur_x, revealed, return_hidden=True)
    return revealed, total_bits, cur_x, h


@torch.no_grad()
def eval_gen(args, model, metric, decoder, predictor, generator, items, q_val,
             rec, probe_name, k_values, max_items=16):
    predictor.eval(); generator.eval()
    device = args.device
    grid = decoder.grid_size; n_slots = grid * grid
    pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
    dec_dtype = next(decoder.parameters()).dtype
    mask_content = (decoder.mask_token.detach().float().reshape(1, 1, -1) + pos.unsqueeze(0))
    rows = []
    for i in range(min(max_items, len(items))):
        item = items[i]
        item_dec = cast_item_for_decoder(item, dec_dtype, device)
        q_gt = q_val[i:i + 1].to(device=device, dtype=torch.float32)
        xq_gt = predictor.reconstruct(q_gt).float()
        latent, cond_x = build_predictor_inputs(decoder, item, device)
        for kv in k_values:
            if kv < 0 or kv > args.set_steps:
                continue
            revealed, bits_total, cur_x, h = select_hard_context(
                predictor, latent, cond_x, q_gt, xq_gt, kv, args.set_steps,
                n_slots, decoder.width)
            hard_content = xq_gt + pos.unsqueeze(0)
            if kv >= args.set_steps:
                easy_gen = hard_content
            else:
                gen_res = generator(h).float()
                easy_gen = mask_content + gen_res
            repl_gen = torch.where(revealed.unsqueeze(-1), hard_content, easy_gen).float()
            repl_mask = torch.where(revealed.unsqueeze(-1), hard_content,
                                    mask_content.expand(1, n_slots, -1)).float()
            out = {}
            for variant, repl in (("gen", repl_gen), ("maskfill", repl_mask)):
                def tf(mask_in, repl=repl):
                    return repl.to(dtype=mask_in.dtype)
                pred, _ = decode_with_mask_transform(model, item_dec, device, tf)
                m = compute_metrics(metric, item["target"], pred)
                out[variant] = (m["lpips"], m["dists"], m["psnr"], m["msssim"])
            n_trans = int(revealed.sum().item())
            row = dict(probe=probe_name, item=i, k_steps=int(kv),
                       transmitted_tokens=n_trans, bits_total=float(bits_total),
                       bits_per_transmitted=float(bits_total) / max(1, n_trans),
                       extra_bpp_720p=float(bits_total) / (1280.0 * 720.0))
            for variant in ("gen", "maskfill"):
                row[f"{variant}_lpips"], row[f"{variant}_dists"], \
                    row[f"{variant}_psnr"], row[f"{variant}_msssim"] = out[variant]
            base = item.get("baseline_metrics", None)
            if base is not None:
                row["baseline_lpips"] = base["lpips"]; row["baseline_dists"] = base["dists"]
            rec.add(**row); rows.append(row)
    for kv in k_values:
        sub = [r for r in rows if r["k_steps"] == kv]
        if sub:
            log(f"{probe_name} K={kv}/{args.set_steps} n={len(sub)} "
                f"bits={np.mean([r['bits_total'] for r in sub]):.1f} "
                f"bits_tok={np.mean([r['bits_per_transmitted'] for r in sub if r['transmitted_tokens'] > 0] or [0]):.1f} "
                f"extra_bpp720={np.mean([r['extra_bpp_720p'] for r in sub]):.6f} "
                f"gen={np.mean([r['gen_lpips'] for r in sub]):.5f}/{np.mean([r['gen_dists'] for r in sub]):.5f} "
                f"mask={np.mean([r['maskfill_lpips'] for r in sub]):.5f}/{np.mean([r['maskfill_dists'] for r in sub]):.5f}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="s2gen_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_gen_ckpt", default="")
    p.add_argument("--pred_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/pred_scalar_29115_s2_step5000.pt")
    p.add_argument("--qada_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/qada_29100_step10000.pt")
    p.add_argument("--artifact",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/rvq_pca_d256_k4096_r4_v1.pt")
    p.add_argument("--tables",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/scalar_entropy_tables_scalar_bs_v1.pt")
    p.add_argument("--delta", type=float, default=1.6)
    p.add_argument("--vq_dim", type=int, default=64)
    p.add_argument("--train_part_dir", default="/gdata1/zhaojy/datasets/progvc720/part_0001")
    p.add_argument("--train_extra_parts", nargs="*", default=["/gdata1/zhaojy/datasets/progvc720/part_0005"])
    p.add_argument("--train_clips", type=int, default=2048)
    p.add_argument("--val_clips", type=int, default=64)
    p.add_argument("--train_frames", type=int, default=4)
    p.add_argument("--train_crop", type=int, default=256)
    p.add_argument("--train_qps", nargs="+", type=int, default=[0, 2, 4, 7])
    p.add_argument("--set_steps", type=int, default=8)
    p.add_argument("--gen_hidden", type=int, default=2048)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_eval_items", type=int, default=16)
    p.add_argument("--eval_k", nargs="+", type=int, default=[0, 1, 2, 4, 8])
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

    rec = Recorder(out_root, "ar_s2gen", args.tag)
    all_eval_rows = []
    try:
        train_files, val_files = collect_files(args)
        train_items = load_or_build_items(args, train_files, "train", model, dlf,
                                          metric, rec, build_items_from_files)
        val_items = load_or_build_items(args, val_files, "val", model, dlf,
                                        metric, rec, build_items_from_files)
        dlf = dlf.to("cpu"); del dlf; torch.cuda.empty_cache()

        decoder = model.decoder; decoder.float()
        qck = torch.load(args.qada_ckpt, map_location="cpu")
        decoder.load_state_dict(qck["decoder_state_dict"], strict=True)
        ca = qck.get("args", {}) if isinstance(qck.get("args", {}), dict) else {}
        adapter = MaskAdapter(in_dim=768, out_dim=decoder.width,
                              hidden=int(ca.get("adapter_hidden", 2048)),
                              grid=decoder.grid_size,
                              use_conv=bool(ca.get("adapter_conv", 1))).to(args.device).float()
        adapter.load_state_dict(qck["adapter_state_dict"], strict=True)
        adapter.eval()
        for q in adapter.parameters(): q.requires_grad_(False)
        for q in decoder.parameters(): q.requires_grad_(False)
        old_flash = ga_module._HAS_FLASH_ATTN
        ga_module._HAS_FLASH_ATTN = False

        art = torch.load(args.artifact, map_location="cpu", weights_only=False)
        mu = art["mu"].to(args.device).float()
        V = art["V"].to(args.device).float()
        evals = art["evals"].to(args.device).float()
        st_full = evals.clamp_min(1e-12).sqrt()
        d = min(args.vq_dim, V.shape[1])
        Vd = V[:, :d].contiguous(); st = st_full[:d].contiguous()
        tab = torch.load(args.tables, map_location="cpu", weights_only=False)["tables"][str(args.delta)]
        lo_list = list(tab["lo"]); hi_list = list(tab["hi"])
        lo_t = torch.tensor(lo_list, dtype=torch.long); hi_t = torch.tensor(hi_list, dtype=torch.long)
        max_bins = int((hi_t - lo_t + 1).max().item())

        q_train = precompute_q(adapter, train_items, mu, Vd, st, args.delta,
                               lo_t, hi_t, args.device, "train", log)
        q_val = precompute_q(adapter, val_items, mu, Vd, st, args.delta,
                             lo_t, hi_t, args.device, "val", log)

        pck = torch.load(args.pred_ckpt, map_location="cpu")
        pa = pck.get("args", {})
        predictor = ScalarSetPredictor(
            width=decoder.width, n_slots=decoder.grid_size ** 2, n_latent=32,
            vq_dim=d, max_bins=max_bins,
            n_self_layers=int(pa.get("self_layers", 4)),
            n_heads=int(pa.get("heads", 8)),
            mlp_ratio=float(pa.get("mlp_ratio", 2.0)),
        ).to(args.device).float()
        predictor.load_state_dict(pck["predictor_state_dict"], strict=True)
        predictor.eval()
        for q in predictor.parameters(): q.requires_grad_(False)
        log(f"loaded frozen predictor {args.pred_ckpt} step={pck.get('step','?')}")

        generator = TokenGenerator(width=decoder.width, hidden=args.gen_hidden).to(args.device).float()
        if args.init_gen_ckpt:
            gck = torch.load(args.init_gen_ckpt, map_location="cpu")
            generator.load_state_dict(gck["generator_state_dict"], strict=True)
            log(f"loaded generator {args.init_gen_ckpt} step={gck.get('step','?')}")
        log(f"generator params={sum(p.numel() for p in generator.parameters())/1e6:.2f}M hidden={args.gen_hidden}")

        grid = decoder.grid_size; n_slots = grid * grid
        pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
        dec_dtype = next(decoder.parameters()).dtype
        mask_content = (decoder.mask_token.detach().float().reshape(1, 1, -1) + pos.unsqueeze(0))

        def lr_lambda(step):
            if step < args.warmup_steps:
                return float(step + 1) / float(max(1, args.warmup_steps))
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

        opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        milestones = sorted(set([max(1, args.steps // 4), max(1, args.steps // 2), args.steps]))
        generator.train()
        log(f"s2gen train start steps={args.steps} milestones={milestones} "
            f"K range=[0,{args.set_steps-1}] set_steps={args.set_steps}")
        loss_hist = []
        t0 = time.time()
        for step in range(1, args.steps + 1):
            idx = random.randrange(len(train_items))
            it = train_items[idx]
            q_gt = q_train[idx:idx + 1].to(args.device, dtype=torch.float32)
            xq_gt = predictor.reconstruct(q_gt).detach()
            latent, cond_x = build_predictor_inputs(decoder, it, args.device)
            k_transmit = random.randint(0, args.set_steps - 1)
            revealed, bits_total, _, h = select_hard_context(
                predictor, latent, cond_x, q_gt, xq_gt, k_transmit, args.set_steps,
                n_slots, decoder.width)
            gen_res = generator(h).float()
            hard_content = xq_gt + pos.unsqueeze(0)
            easy_content = mask_content + gen_res
            repl = torch.where(revealed.unsqueeze(-1), hard_content, easy_content).float()
            item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
            def tf(mask_in, repl=repl):
                return repl.to(dtype=mask_in.dtype)
            pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
            loss = opt_loss(metric, it["target"], pred, "lpips_dists")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0).item())
            opt.step(); sched.step()
            lv = float(loss.detach().item())
            loss_hist.append(lv)
            if step == 1 or step % args.log_every == 0 or step == args.steps or step in milestones:
                recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                log(f"s2gen step {step}/{args.steps} loss={lv:.4f} avg={recent:.4f} "
                    f"K={k_transmit}/{args.set_steps} bits={bits_total:.0f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} gd={gn:.2f} mem={mem:.2f}G "
                    f"elapsed={time.time()-t0:.1f}s")
                rec.add(probe="s2gen_step", step=step, loss=lv, loss_avg=recent,
                        k_transmit=k_transmit, bits=bits_total,
                        lr=opt.param_groups[0]["lr"], grad=gn, mem_gb=mem,
                        elapsed_s=time.time() - t0)
            if step in milestones:
                ck = out_root / "ar" / f"gen_{args.tag}_step{step}.pt"
                torch.save(dict(step=step,
                                generator_state_dict={k: v.detach().cpu() for k, v in generator.state_dict().items()},
                                args=vars(args), pred_ckpt=args.pred_ckpt,
                                qada_ckpt=args.qada_ckpt, artifact=args.artifact,
                                tables=args.tables, delta=args.delta), ck)
                log(f"s2gen ckpt saved {ck}")
                if args.eval_at_milestones and val_items:
                    generator.eval()
                    rows = eval_gen(args, model, metric, decoder, predictor, generator,
                                    val_items, q_val, rec, f"s2gen{step}_eval",
                                    args.eval_k, max_items=args.val_eval_items)
                    all_eval_rows.extend(rows)
                    generator.train()

        sp = out_root / "results" / f"ar_s2gen_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=all_eval_rows), f,
                      indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("STAGE2 GEN TRAIN DONE")


if __name__ == "__main__":
    main()
