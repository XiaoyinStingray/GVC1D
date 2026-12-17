#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-sar_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[sar_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

"$PY" -u mask_replace/ar_scalar_train.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --qada_ckpt "$OUT/ar/qada_29100_step10000.pt" \
  --artifact "$OUT/ar/rvq_pca_d256_k4096_r4_v1.pt" \
  --tables "$OUT/ar/scalar_entropy_tables_scalar_bs_v1.pt" \
  --delta 1.6 --vq_dim 64 \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 --train_frames 4 --train_crop 256 \
  --train_qps 0 2 4 7 --seed 0 \
  --self_layers 4 --heads 8 --mlp_ratio 2.0 \
  --steps 10000 --warmup_steps 200 --lr 2e-4 --weight_decay 1e-4 \
  --stage2_steps 5000 --stage2_lr 1e-4 --stage2_warmup_steps 200 \
  --stage2_set_steps 8 --stage2_k_min 0 --stage2_k_max -1 --stage2_min_tf_prob 0.5 \
  --log_every 100 --val_eval_items 32 --val_stats_items 24 \
  --eval_p 0.125 0.25 0.5 \
  --eval_set_steps 8 --eval_set_k 0 2 4 8 --eval_set_items 6 \
  --eval_at_milestones 1 --save_at_milestones 1 \
  > "$LOG/${TAG}_sar.log" 2>&1
RC=$?
echo "[sar_driver] tag=$TAG end=$(date) rc=$RC" | tee -a "$DRIVER"
exit "$RC"
