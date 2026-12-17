#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar/cache" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-scan_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[scan_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

"$PY" -u mask_replace/ar_final_scan.py \
  --gpu 0 --out_root "$OUT" --tag final_scan \
  --datasets HEVC_B UVG --val_items 256 \
  --eval_clips 0-4 --eval_frames 1-4 --eval_qps 0 2 4 7 \
  --eval_k 1 2 4 8 --half_decoder_test 1 \
  > "$LOG/${TAG}_scan.log" 2>&1
RC=$?
echo "[scan_driver] tag=$TAG end=$(date) rc=$RC" | tee -a "$DRIVER"
exit "$RC"
