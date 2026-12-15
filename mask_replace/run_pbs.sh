#!/bin/bash
# Inner PBS driver: single-GPU run (PBS assigned one GPU, visible as cuda:0).
# No CUDA_VISIBLE_DEVICES assignment anywhere; run.py selects --gpu 0.
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/run.py
TAG=${MASK_TAG:-pbs_$(date +%Y%m%d_%H%M%S)}
read -r -a CLIPS <<< "${MASK_CLIPS:-0 1 2 3 4}"
read -r -a FRAMES <<< "${MASK_FRAMES:-1-4}"
read -r -a QPS <<< "${MASK_QPS:-0 2 4 7}"
read -r -a STATES <<< "${MASK_STATES:-s0 s1 s2 s3}"
read -r -a FRACS <<< "${MASK_FRACTIONS:-0.0 0.0625 0.125 0.25 0.5 1.0}"
STEPS=${MASK_STEPS:-20}
VIDEO_STEPS=${MASK_VIDEO_STEPS:-10}
MAX_S1=${MASK_MAX_FRAMES_S1:-0}
MAX_VID=${MASK_MAX_FRAMES_VIDEO:-0}
LR=${MASK_LR:-0.002}

COMMON=(--dataset "${MASK_DATASET:-HEVC_B}" --out_root "$OUT" --tag "$TAG"
        --clips "${CLIPS[@]}" --frames "${FRAMES[@]}" --qps "${QPS[@]}"
        --steps "$STEPS" --video_steps "$VIDEO_STEPS" --lr "$LR"
        --max_frames_s1 "$MAX_S1" --max_frames_video "$MAX_VID"
        --fractions "${FRACS[@]}")

echo "[run_pbs] tag=$TAG clip=${CLIPS[*]} frames=${FRAMES[*]} qps=${QPS[*]} states=${STATES[*]} gpu=0" | tee "$LOG/${TAG}_driver.log"

"$PY" -u "$SCRIPT" "${COMMON[@]}" --states "${STATES[@]}" --gpu 0 \
  > "$LOG/${TAG}_gpu0.log" 2>&1
R0=$?
echo "[run_pbs] rc=$R0 $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$R0"
