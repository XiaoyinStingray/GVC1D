#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-cbad_$(date +%Y%m%d_%H%M%S)}
VP_TAG=${CB_VP_TAG:-vp2_29074}
VP_CKPT="$OUT/ar/vp_${VP_TAG}_step5000.pt"
CB_PATH="$OUT/ar/codebook_vp_k16384_d16_trainlat_${VP_TAG}.pt"
DRIVER=$LOG/${TAG}_driver.log
echo "[cbad_driver] tag=$TAG vp_tag=$VP_TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

# Offline codebook from cached train latents (frozen adapter+P from VP step5000)
"$PY" -u mask_replace/ar_codebook_offline.py \
  --gpu 0 --tag "$VP_TAG" --out_root "$OUT" \
  --init_ckpt "$VP_CKPT" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 \
  --codebook_size 16384 --kmeans_iters 25 --max_tokens 1048576 \
  --out_codebook "$CB_PATH" \
  > "$LOG/${TAG}_cb.log" 2>&1
RC1=$?
echo "[cbad_driver] codebook rc=$RC1 $(date)" | tee -a "$DRIVER"
if [ "$RC1" -ne 0 ]; then exit "$RC1"; fi

# Decoder adaptation with frozen codebook
"$PY" -u mask_replace/ar_adapt.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$VP_CKPT" --codebook "$CB_PATH" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 \
  --steps "${CBAD_STEPS:-5000}" --warmup_steps 200 --lr_decoder 1e-5 \
  --vq_set_steps 8 --vq_p0_prob 0.10 --vq_p1_prob 0.35 \
  --log_every 100 --eval_p 0 0.0625 0.125 0.25 0.5 1.0 --val_eval_items 64 \
  > "$LOG/${TAG}_adapt.log" 2>&1
RC2=$?
echo "[cbad_driver] adapt rc=$RC2 end=$(date)" | tee -a "$DRIVER"
exit "$RC2"
