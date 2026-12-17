#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-qada_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[qada_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

"$PY" -u mask_replace/ar_qada.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$OUT/finetune/ft2_28930_step100000.pt" \
  --artifact "$OUT/ar/rvq_pca_d256_k4096_r4_v1.pt" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 --train_frames 4 --train_crop 256 \
  --train_qps 0 2 4 7 --seed 0 \
  --vq_dim 64 --deltas 0.4,0.8,1.2,1.6 \
  --steps 10000 --warmup_steps 200 --lr_decoder 2e-5 --log_every 100 \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 --val_eval_items 64 \
  > "$LOG/${TAG}_qada.log" 2>&1
RC=$?
echo "[qada_driver] tag=$TAG end=$(date) rc=$RC" | tee -a "$DRIVER"
exit "$RC"
