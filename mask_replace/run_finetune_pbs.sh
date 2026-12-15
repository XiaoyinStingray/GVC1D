#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/finetune.py
TAG=${MASK_TAG:-ft_$(date +%Y%m%d_%H%M%S)}
echo "[ft_driver] tag=$TAG $(date)" | tee "$LOG/${TAG}_driver.log"
"$PY" -u "$SCRIPT" \
  --tag "$TAG" --out_root "$OUT" --gpu 0 \
  --train_clips "${FT_TRAIN_CLIPS:-64}" \
  --steps "${FT_STEPS:-1200}" \
  --lr_decoder "${FT_LR_DECODER:-5e-5}" \
  --lr_adapter "${FT_LR_ADAPTER:-2e-4}" \
  > "$LOG/${TAG}.log" 2>&1
RC=$?
echo "[ft_driver] rc=$RC $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
