#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/finetune_big.py
TAG=${MASK_TAG:-ft2_$(date +%Y%m%d_%H%M%S)}
echo "[ft2_driver] tag=$TAG $(date)" | tee "$LOG/${TAG}_driver.log"
"$PY" -u "$SCRIPT" \
  --tag "$TAG" --out_root "$OUT" --gpu 0 \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${FT_TRAIN_CLIPS:-2048}" \
  --val_clips "${FT_VAL_CLIPS:-64}" \
  --steps "${FT_STEPS:-100000}" \
  --lr_decoder "${FT_LR_DECODER:-2e-5}" \
  --lr_adapter "${FT_LR_ADAPTER:-2e-4}" \
  --warmup_steps "${FT_WARMUP:-200}" \
  --p_zero_prob "${FT_P0:-0.30}" \
  --adapter_hidden "${FT_ADAPTER_HIDDEN:-2048}" \
  --adapter_conv "${FT_ADAPTER_CONV:-1}" \
  > "$LOG/${TAG}.log" 2>&1
RC=$?
echo "[ft2_driver] rc=$RC $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
