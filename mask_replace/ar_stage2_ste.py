#!/usr/bin/env python3
"""Stage2-1 teacher-forcing + Stage2-2 rollout STE (continuous argmax backprop).

Stage2-1: pure teacher-forced set-by-set AR CE/bits training (always feed GT).
Stage2-2: actual inference rollout (hard argmax easy tokens fed back), but
generated easy slots replace unrevealed dec decoder inputs with straight-through
continuous argmax expectation, and train predictor with decoder LPIPS+DISTS +
hard-token bits loss.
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
    decode_with_mask_transform,
)
from mask_replace.finetune import load_dlf
from mask_replace.finetune_big import (
    MaskAdapter, collect_files, cast_item_for_decoder, build_items_from_files,
)
from mask_replace.ar_cache import load_or_build_items
from mask_replace.ar_model import build_predictor_inputs, _select_topk_per_row
from mask_replace.ar_scalar_train import (
    ScalarSetPredictor, precompute_q, eval_set_scalar, eval_selection,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tag", default="s2ste_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_pred_ckpt",
                   default="/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/ar/pred_scalar_29115_s1_step10000.pt")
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
    p.add_argument("--self_layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--tf_steps", type=int, default=3000)
    p.add_argument("--tf_lr", type=float, default=5e-5)
    p.add_argument("--tf_warmup", type=int, default=100)
    p.add_argument("--ste_steps", type=int, default=2000)
    p.add_argument("--ste_lr", type=float, default=5e-5)
    p.add_argument("--ste_warmup", type=int, default=100)
    p.add_argument("--set_steps", type=int, default=8)
    p.add_argument("--k_min", type=int, default=0)
    p.add_argument("--k_max", type=int, default=7)
    p.add_argument("--bits_weight", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_eval_items", type=int, default=24)
    p.add_argument("--eval_p", nargs="+", type=float, default=[0.125, 0.25, 0.5])
    p.add_argument("--eval_set_steps", type=int, default=8)
    p.add_argument("--eval_set_k", nargs="+", type=int, default=[0, 2, 4, 8])
    p.add_argument("--eval_set_items", type=int, default=8)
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

    rec = Recorder(out_root, "ar_s2ste", args.tag)
    all_eval_rows = []
    all_set_rows = []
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
        val_indices = list(range(len(val_items)))

        pck = torch.load(args.init_pred_ckpt, map_location="cpu")
        pa = pck.get("args", {})
        predictor = ScalarSetPredictor(
            width=decoder.width, n_slots=decoder.grid_size ** 2, n_latent=32,
            vq_dim=d, max_bins=max_bins,
            n_self_layers=int(pa.get("self_layers", args.self_layers)),
            n_heads=int(pa.get("heads", args.heads)),
            mlp_ratio=float(pa.get("mlp_ratio", args.mlp_ratio)),
        ).to(args.device).float()
        predictor.load_state_dict(pck["predictor_state_dict"], strict=True)
        log(f"loaded predictor {args.init_pred_ckpt} step={pck.get('step','?')} "
            f"params={sum(p.numel() for p in predictor.parameters())/1e6:.2f}M")

        grid = decoder.grid_size; n_slots = grid * grid
        pos = decoder.positional_embedding[1:1 + n_slots].detach().float()
        dec_dtype = next(decoder.parameters()).dtype

        def make_lr_lambda(total_steps, warmup_steps):
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return lr_lambda

        # ---------------- Stage2-1: pure teacher forcing ----------------
        if args.tf_steps > 0:
            predictor.train()
            predictor.use_checkpoint = False
            opt = torch.optim.AdamW(predictor.parameters(), lr=args.tf_lr,
                                    weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(args.tf_steps, args.tf_warmup))
            milestones = sorted(set([max(1, args.tf_steps // 2), args.tf_steps]))
            log(f"stage2-1 TF start steps={args.tf_steps} milestones={milestones} set_steps={args.set_steps}")
            loss_hist = []
            t0 = time.time()
            n_steps = args.set_steps
            for step in range(1, args.tf_steps + 1):
                idx = random.randrange(len(train_items))
                it = train_items[idx]
                q_gt = q_train[idx:idx + 1].to(args.device, dtype=torch.float32)
                latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                kmax = n_steps
                k_transmit = random.randint(args.k_min, kmax)
                opt.zero_grad(set_to_none=True)
                cur_q = torch.zeros_like(q_gt)
                revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=args.device)
                steps_left = n_steps
                total_bits = 0.0; total_count = 0
                for t in range(n_steps):
                    remaining = ~revealed
                    rem_count = remaining.sum(dim=-1)
                    if int(rem_count.max().item()) == 0:
                        break
                    logits = predictor(latent, cond_x, cur_q, revealed)
                    bits, ent = predictor.nll_entropy_bits(logits, q_gt)
                    with torch.no_grad():
                        k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                        score = (ent if t < k_transmit else -ent).masked_fill(~remaining, -1e9)
                        sel = _select_topk_per_row(score, remaining, k_rows)
                    loss_t = bits[sel].sum() / float(n_slots)
                    total_bits += float(bits[sel].sum().detach().item())
                    total_count += int(sel.sum().item())
                    loss_t.backward()
                    with torch.no_grad():
                        # pure teacher forcing: always feed GT token at revealed slots
                        cur_q = torch.where(sel.unsqueeze(-1), q_gt, cur_q)
                        revealed = revealed | sel
                    steps_left -= 1
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt.step(); sched.step()
                lv = total_bits / float(max(1, total_count))
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.tf_steps or step in milestones:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    log(f"s2tf step {step}/{args.tf_steps} bits/tok={lv:.2f} avg={recent:.2f} "
                        f"K={k_transmit}/{n_steps} lr={opt.param_groups[0]['lr']:.2e} "
                        f"gd={gn:.2f} mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="s2tf_step", step=step, bits_per_token=lv, bits_avg=recent,
                            k_transmit=k_transmit, lr=opt.param_groups[0]["lr"], grad=gn,
                            mem_gb=mem, elapsed_s=time.time() - t0)
                if step in milestones:
                    ck = out_root / "ar" / f"pred_{args.tag}_s2tf_step{step}.pt"
                    torch.save(dict(step=step,
                                    predictor_state_dict={k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                                    args=vars(args), qada_ckpt=args.qada_ckpt,
                                    artifact=args.artifact, tables=args.tables, delta=args.delta), ck)
                    log(f"s2tf ckpt saved {ck}")

        # ---------------- Stage2-2: rollout STE perceptual training ----------------
        if args.ste_steps > 0:
            predictor.train()
            predictor.use_checkpoint = True
            opt2 = torch.optim.AdamW(predictor.parameters(), lr=args.ste_lr,
                                     weight_decay=args.weight_decay)
            sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, make_lr_lambda(args.ste_steps, args.ste_warmup))
            milestones2 = sorted(set([max(1, args.ste_steps // 4),
                                      max(1, args.ste_steps // 2), args.ste_steps]))
            log(f"stage2-2 STE start steps={args.ste_steps} milestones={milestones2} "
                f"k=[{args.k_min},{min(args.k_max, args.set_steps - 1)}] bits_w={args.bits_weight}")
            loss_hist = []
            t0 = time.time()
            n_steps = args.set_steps
            kmax = min(args.k_max, n_steps - 1)
            for step in range(1, args.ste_steps + 1):
                idx = random.randrange(len(train_items))
                it = train_items[idx]
                q_gt = q_train[idx:idx + 1].to(args.device, dtype=torch.float32)
                with torch.no_grad():
                    latent, cond_x = build_predictor_inputs(decoder, it, args.device)
                x_hard_all = predictor.reconstruct(q_gt).detach()
                k_transmit = random.randint(args.k_min, kmax)
                item_dec = cast_item_for_decoder(it, dec_dtype, args.device)
                opt2.zero_grad(set_to_none=True)
                final_x = torch.zeros(1, n_slots, decoder.width, device=args.device, dtype=torch.float32)
                context_x = final_x.detach()
                revealed = torch.zeros(q_gt.shape[:2], dtype=torch.bool, device=args.device)
                steps_left = n_steps
                total_bits = 0.0; total_trans = 0
                bits_loss = torch.zeros((), device=args.device)
                for t in range(n_steps):
                    remaining = ~revealed
                    rem_count = remaining.sum(dim=-1)
                    if int(rem_count.max().item()) == 0:
                        break
                    logits = predictor.forward_with_slots(latent, cond_x, context_x, revealed)
                    bits, ent = predictor.nll_entropy_bits(logits, q_gt)
                    with torch.no_grad():
                        k_rows = torch.clamp(torch.ceil(rem_count.float() / max(1, steps_left)).long(), min=1)
                        score = (ent if t < k_transmit else -ent).masked_fill(~remaining, -1e9)
                        sel = _select_topk_per_row(score, remaining, k_rows)
                    if t < k_transmit:
                        final_x = torch.where(sel.unsqueeze(-1), x_hard_all, final_x)
                        bits_loss = bits_loss + bits[sel].sum() / float(n_slots)
                        total_bits += float(bits[sel].sum().detach().item())
                        total_trans += int(sel.sum().item())
                    else:
                        q_hard = predictor.argmax_q(logits).to(torch.float32)
                        q_soft = predictor.q_soft(logits)
                        q_st = q_hard + q_soft - q_soft.detach()
                        x_gen = predictor.reconstruct(q_st)
                        final_x = torch.where(sel.unsqueeze(-1), x_gen.to(torch.float32), final_x)
                    revealed = revealed | sel
                    context_x = final_x.detach()
                    steps_left -= 1

                repl = (final_x + pos.unsqueeze(0)).float()
                def tf(mask_in, repl=repl):
                    return repl.to(dtype=mask_in.dtype)
                pred, _ = decode_with_mask_transform(model, item_dec, args.device, tf)
                rec_loss = opt_loss(metric, it["target"], pred, "lpips_dists")
                loss = rec_loss + args.bits_weight * bits_loss
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0).item())
                opt2.step(); sched2.step()
                lv = float(rec_loss.detach().item())
                loss_hist.append(lv)
                if step == 1 or step % args.log_every == 0 or step == args.ste_steps or step in milestones2:
                    recent = sum(loss_hist[-min(args.log_every, step):]) / min(args.log_every, step)
                    mem = torch.cuda.max_memory_allocated(args.device) / 1e9
                    btok = total_bits / max(1, total_trans)
                    log(f"s2ste step {step}/{args.ste_steps} loss={lv:.4f} avg={recent:.4f} "
                        f"bits_hard={float(bits_loss.detach()):.2f} bits/tok_hard={btok:.1f} "
                        f"K={k_transmit}/{n_steps} lr={opt2.param_groups[0]['lr']:.2e} "
                        f"gd={gn:.2f} mem={mem:.2f}G elapsed={time.time()-t0:.1f}s")
                    rec.add(probe="s2ste_step", step=step, loss=lv, loss_avg=recent,
                            bits_hard=float(bits_loss.detach()), bits_per_hard=btok,
                            k_transmit=k_transmit, lr=opt2.param_groups[0]["lr"],
                            grad=gn, mem_gb=mem, elapsed_s=time.time() - t0)
                if step in milestones2:
                    ck = out_root / "ar" / f"pred_{args.tag}_s2ste_step{step}.pt"
                    torch.save(dict(step=step,
                                    predictor_state_dict={k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                                    args=vars(args), qada_ckpt=args.qada_ckpt,
                                    artifact=args.artifact, tables=args.tables, delta=args.delta), ck)
                    log(f"s2ste ckpt saved {ck}")
                    if args.eval_at_milestones and val_items:
                        predictor.use_checkpoint = False
                        rows = eval_set_scalar(args, model, metric, decoder, predictor,
                                               val_items, q_val, val_indices, rec,
                                               f"s2ste{step}_set", args.eval_set_steps,
                                               args.eval_set_k, max_items=args.eval_set_items)
                        all_set_rows.extend(rows)
                        predictor.use_checkpoint = True
                        predictor.train()

        sp = out_root / "results" / f"ar_s2ste_{args.tag}.summary.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(dict(args=vars(args), eval_rows=all_eval_rows, set_rows=all_set_rows),
                      f, indent=2, ensure_ascii=False, default=str)
        log(f"summary -> {sp}")
        ga_module._HAS_FLASH_ATTN = old_flash
    finally:
        rec.close()
    log("STAGE2 STE TRAIN DONE")


if __name__ == "__main__":
    main()
