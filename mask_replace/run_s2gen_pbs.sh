#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-s2gen_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[s2gen_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

"$PY" -u mask_replace/ar_stage2_gen.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --pred_ckpt "$OUT/ar/pred_scalar_29115_s2_step5000.pt" \
  --qada_ckpt "$OUT/ar/qada_29100_step10000.pt" \
  --artifact "$OUT/ar/rvq_pca_d256_k4096_r4_v1.pt" \
  --tables "$OUT/ar/scalar_entropy_tables_scalar_bs_v1.pt" \
  --delta 1.6 --vq_dim 64 \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 --train_frames 4 --train_crop 256 \
  --train_qps 0 2 4 7 --seed 0 \
  --set_steps 8 --gen_hidden 2048 \
  --steps 3000 --warmup_steps 200 --lr 1e-4 --weight_decay 1e-4 \
  --log_every 50 --val_eval_items 24 --eval_k 0 1 2 4 8 \
  --eval_at_milestones 1 \
  > "$LOG/${TAG}_s2gen.log" 2>&1
RC=$?
echo "[s2gen_driver] tag=$TAG end=$(date) rc=$RC" | tee -a "$DRIVER"
exit "$RC"
