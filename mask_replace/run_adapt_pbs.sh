#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-ad_$(date +%Y%m%d_%H%M%S)}
echo "[adapt_driver] tag=$TAG start=$(date)" | tee "$LOG/${TAG}_driver.log"
cd "$REPO"
"$PY" -u mask_replace/ar_adapt.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "${AD_INIT_CKPT:-$OUT/ar/vp_ar_29016_step5000.pt}" \
  --codebook "${AD_CODEBOOK:-$OUT/ar/codebook_vp_k4096_d16_ar_29016.pt}" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${AD_TRAIN_CLIPS:-2048}" --val_clips "${AD_VAL_CLIPS:-64}" \
  --steps "${AD_STEPS:-10000}" --warmup_steps "${AD_WARMUP:-200}" \
  --lr_decoder "${AD_LR_DECODER:-1e-5}" \
  --vq_set_steps "${AD_SET_STEPS:-8}" \
  --vq_p0_prob "${AD_P0:-0.10}" --vq_p1_prob "${AD_P1:-0.35}" \
  --log_every "${AD_LOG_EVERY:-100}" \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 \
  --val_eval_items "${AD_VAL_EVAL_ITEMS:-64}" \
  > "$LOG/${TAG}_adapt.log" 2>&1
RC=$?
echo "[adapt_driver] rc=$RC end=$(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
