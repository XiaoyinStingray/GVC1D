#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-ar_$(date +%Y%m%d_%H%M%S)}
VQ_TAG=${TAG}_vq
DRIVER=$LOG/${TAG}_driver.log
echo "[ar_driver] tag=$TAG vq_tag=$VQ_TAG start=$(date)" | tee "$DRIVER"

cd "$REPO"

# Stage 0b: learned VQ codebook + adapter + decoder joint training (progressive set-by-set)
"$PY" -u mask_replace/ar_vq.py \
  --gpu 0 --tag "$VQ_TAG" --out_root "$OUT" \
  --init_ckpt "$OUT/finetune/ft2_28930_step100000.pt" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${ARQ_TRAIN_CLIPS:-2048}" --val_clips "${ARQ_VAL_CLIPS:-64}" \
  --steps "${ARQ_STEPS:-20000}" --warmup_steps "${ARQ_WARMUP:-200}" \
  --vq_dim "${ARQ_VQ_DIM:-256}" \
  --freeze_adapter "${ARQ_FREEZE_ADAPTER:-1}" \
  --codebook_batch_items "${ARQ_CB_BATCH_ITEMS:-16}" \
  --lr_decoder "${ARQ_LR_DECODER:-1e-5}" \
  --lr_adapter "${ARQ_LR_ADAPTER:-5e-5}" \
  --lr_proj "${ARQ_LR_PROJ:-5e-5}" \
  --codebook_size "${ARQ_CODEBOOK_SIZE:-4096}" \
  --codebook_train_items "${ARQ_CB_TRAIN_ITEMS:-1024}" \
  --codebook_max_tokens "${ARQ_CB_MAX_TOKENS:-262144}" \
  --codebook_kmeans_iters "${ARQ_CB_ITERS:-25}" \
  --vq_set_steps "${ARQ_SET_STEPS:-8}" \
  --vq_p0_prob "${ARQ_P0:-0.15}" --vq_p1_prob "${ARQ_P1:-0.25}" \
  --vq_codebook_weight "${ARQ_CB_W:-0.0}" --vq_commit_weight "${ARQ_CM_W:-0.25}" \
  --ema_decay "${ARQ_EMA_DECAY:-0.9}" \
  --dead_revive_interval "${ARQ_DEAD_INTERVAL:-500}" \
  --dead_window_steps "${ARQ_DEAD_WINDOW:-2000}" \
  --dead_max_revive "${ARQ_DEAD_MAX:-64}" \
  --log_every "${ARQ_LOG_EVERY:-100}" \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 \
  --val_eval_items "${ARQ_VAL_EVAL_ITEMS:-64}" \
  > "$LOG/${VQ_TAG}.log" 2>&1
RC1=$?
echo "[ar_driver] stage0b rc=$RC1 $(date)" | tee -a "$DRIVER"
if [ "$RC1" -ne 0 ]; then
  echo "[ar_driver] stage0b failed, stop." | tee -a "$DRIVER"
  exit "$RC1"
fi

VQ_CKPT="$OUT/ar/vq_${VQ_TAG}_step${ARQ_STEPS:-20000}.pt"
VQ_CODEBOOK="$OUT/ar/codebook_vq_k${ARQ_CODEBOOK_SIZE:-4096}_d${ARQ_VQ_DIM:-256}_${VQ_TAG}.pt"
if [ ! -f "$VQ_CKPT" ] || [ ! -f "$VQ_CODEBOOK" ]; then
  echo "[ar_driver] missing vq outputs: $VQ_CKPT / $VQ_CODEBOOK" | tee -a "$DRIVER"
  exit 2
fi

# Stage 1 + Stage 2: predictor masked training then set-by-set rollout training
"$PY" -u mask_replace/ar_train.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$VQ_CKPT" \
  --codebook "$VQ_CODEBOOK" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${ARQ_TRAIN_CLIPS:-2048}" --val_clips "${ARQ_VAL_CLIPS:-64}" \
  --steps "${AR_PRED_STEPS:-50000}" --warmup_steps 200 \
  --lr 2e-4 --weight_decay 1e-4 \
  --reveal_min 0.0 --reveal_max 0.875 \
  --self_layers 2 --cross_layers 1 --heads 8 --mlp_ratio 2.0 \
  --stage2_steps "${AR_PRED_S2_STEPS:-50000}" \
  --stage2_lr 1e-4 --stage2_warmup_steps 200 \
  --stage2_set_steps 8 --stage2_k_min 0 --stage2_k_max -1 \
  --stage2_min_tf_prob 0.5 \
  --log_every 100 \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 \
  --eval_modes random hard_entropy easy_entropy hard_nll \
  --val_eval_items 128 --val_stats_items 64 \
  --eval_set_steps 8 --eval_set_k 0 2 4 6 8 --eval_set_items 8 \
  --eval_at_milestones 1 \
  --skip_test_eval 1 \
  > "$LOG/${TAG}.log" 2>&1
RC2=$?
echo "[ar_driver] predictor rc=$RC2 end=$(date)" | tee -a "$DRIVER"
exit "$RC2"
