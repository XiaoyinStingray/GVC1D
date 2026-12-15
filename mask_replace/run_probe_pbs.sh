#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/probe.py
TAG=${MASK_TAG:-probe_$(date +%Y%m%d_%H%M%S)}
echo "[probe_driver] tag=$TAG $(date)" | tee "$LOG/${TAG}_driver.log"
"$PY" -u "$SCRIPT" \
  --probes p1_tf_global p1_tf_block p2_additive p3_cond_slot p4_adapter \
  --clips 0 4 --frames 1-4 --qps 0 7 --gpu 0 --tag "$TAG" --out_root "$OUT" \
  > "$LOG/${TAG}.log" 2>&1
RC=$?
echo "[probe_driver] rc=$RC $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
