#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/explore.py
TAG=${MASK_TAG:-explore_$(date +%Y%m%d_%H%M%S)}
echo "[explore_driver] tag=$TAG $(date)" | tee "$LOG/${TAG}_driver.log"
"$PY" -u "$SCRIPT" \
  --clips 0-4 --frames 1-16 --qps 0 2 4 7 --gpu 0 --tag "$TAG" --out_root "$OUT" \
  > "$LOG/${TAG}.log" 2>&1
RC=$?
echo "[explore_driver] rc=$RC $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
