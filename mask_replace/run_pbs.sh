#!/bin/bash
# Inner PBS driver: runs mask_replace states in two independent GPU processes.
# No CUDA_VISIBLE_DEVICES assignment anywhere; each process selects its own GPU
# with run.py --gpu <idx> from the GPUs assigned by PBS/container.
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
read -r -a STATES0 <<< "${MASK_GPU0_STATES:-s0 s1}"
read -r -a STATES1 <<< "${MASK_GPU1_STATES:-s2 s3}"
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

echo "[run_pbs] tag=$TAG clip=${CLIPS[*]} frames=${FRAMES[*]} qps=${QPS[*]} states0=${STATES0[*]} states1=${STATES1[*]}" | tee "$LOG/${TAG}_driver.log"

"$PY" -u "$SCRIPT" "${COMMON[@]}" --states "${STATES0[@]}" --gpu 0 \
  > "$LOG/${TAG}_gpu0.log" 2>&1 &
P0=$!
"$PY" -u "$SCRIPT" "${COMMON[@]}" --states "${STATES1[@]}" --gpu 1 \
  > "$LOG/${TAG}_gpu1.log" 2>&1 &
P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
echo "[run_pbs] gpu0 rc=$R0 gpu1 rc=$R1 $(date)" | tee -a "$LOG/${TAG}_driver.log"
[ "$R0" = 0 ] && [ "$R1" = 0 ]
