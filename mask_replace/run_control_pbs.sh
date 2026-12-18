#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-ctrl_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[ctrl_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

"$PY" -u mask_replace/ar_control.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$OUT/finetune/ft2_28930_step100000.pt" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 --train_frames 4 --train_crop 256 \
  --train_qps 0 2 4 7 --seed 0 \
  --n_control 8 --enc_layers 4 --heads 8 --mlp_ratio 2.0 \
  --codebook_size 256 --commit_weight 0.0125 --cb_weight 0.05 --usage_weight 0.05 --no_vq 1 \
  --unfreeze_decoder 1 --lr_decoder 5e-6 \
  --steps 6000 --warmup_steps 100 --lr 3e-4 --lr_cb 1e-3 --weight_decay 1e-4 \
  --p_zero 0.25 --log_every 100 \
  --eval_k 0 1 2 4 8 --val_eval_items 16 --eval_at_milestones 1 \
  --save_at_milestones 1 \
  > "$LOG/${TAG}_ctrl.log" 2>&1
RC=$?
echo "[ctrl_driver] tag=$TAG end=$(date) rc=$RC" | tee -a "$DRIVER"
exit "$RC"
