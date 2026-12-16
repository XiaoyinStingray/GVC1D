#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-ar_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[vp_driver] tag=$TAG start=$(date)" | tee "$DRIVER"

cd "$REPO"

# Stage 0b: VP-VAE decoupled perturbation training (official VectorPerturbation)
"$PY" -u mask_replace/ar_vp.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$OUT/finetune/ft2_28930_step100000.pt" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${VP_TRAIN_CLIPS:-2048}" --val_clips "${VP_VAL_CLIPS:-64}" \
  --steps "${VP_STEPS:-20000}" --warmup_steps "${VP_WARMUP:-200}" \
  --lr_decoder "${VP_LR_DECODER:-1e-5}" \
  --lr_proj "${VP_LR_PROJ:-5e-5}" \
  --freeze_adapter 1 \
  --vq_dim "${VP_VQ_DIM:-16}" \
  --proj_hidden "${VP_PROJ_HIDDEN:-1024}" \
  --codebook_size "${VP_CODEBOOK_SIZE:-4096}" \
  --vp_eta "${VP_ETA:-1.0}" \
  --vp_cluster_size_rate "${VP_CLUSTER_RATE:-16.0}" \
  --vp_k4nn "${VP_K4NN:-8}" \
  --vp_vector_norm none-var \
  --vp_chunk_size "${VP_CHUNK:-128}" \
  --vp_update_prob "${VP_UPDATE_PROB:-0.1}" \
  --norm_weight "${VP_NORM_W:-1.0}" \
  --vq_set_steps "${VP_SET_STEPS:-8}" \
  --vq_p0_prob "${VP_P0:-0.15}" --vq_p1_prob "${VP_P1:-0.25}" \
  --log_every "${VP_LOG_EVERY:-100}" \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 \
  --val_eval_items "${VP_VAL_EVAL_ITEMS:-64}" \
  > "$LOG/${TAG}_vp.log" 2>&1
RC1=$?
echo "[vp_driver] stage0 vp rc=$RC1 $(date)" | tee -a "$DRIVER"
if [ "$RC1" -ne 0 ]; then
  echo "[vp_driver] stage0 failed, stop." | tee -a "$DRIVER"
  exit "$RC1"
fi

VP_CKPT="$OUT/ar/vp_${TAG}_step${VP_STEPS:-20000}.pt"
VP_CODEBOOK="$OUT/ar/codebook_vp_k${VP_CODEBOOK_SIZE:-4096}_d${VP_VQ_DIM:-16}_${TAG}.pt"
if [ ! -f "$VP_CKPT" ] || [ ! -f "$VP_CODEBOOK" ]; then
  echo "[vp_driver] missing vp outputs: $VP_CKPT / $VP_CODEBOOK" | tee -a "$DRIVER"
  exit 2
fi

# Stage 1 + Stage 2 predictor (existing ar_train; codebook format mlp_res-compatible)
"$PY" -u mask_replace/ar_train.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$VP_CKPT" \
  --codebook "$VP_CODEBOOK" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${VP_TRAIN_CLIPS:-2048}" --val_clips "${VP_VAL_CLIPS:-64}" \
  --steps "${VP_PRED_STEPS:-50000}" --warmup_steps 200 \
  --lr 2e-4 --weight_decay 1e-4 \
  --reveal_min 0.0 --reveal_max 0.875 \
  --self_layers 2 --cross_layers 1 --heads 8 --mlp_ratio 2.0 \
  --stage2_steps "${VP_PRED_S2_STEPS:-50000}" \
  --stage2_lr 1e-4 --stage2_warmup_steps 200 \
  --stage2_set_steps 8 --stage2_k_min 0 --stage2_k_max -1 \
  --stage2_min_tf_prob 0.5 \
  --log_every 100 \
  --eval_p 0 0.0625 0.125 0.25 0.5 1.0 \
  --eval_modes random hard_entropy easy_entropy hard_nll \
  --val_eval_items 64 --val_stats_items 64 \
  --eval_set_steps 8 --eval_set_k 0 2 4 6 8 --eval_set_items 8 \
  --eval_at_milestones 1 \
  --skip_test_eval 1 \
  > "$LOG/${TAG}_pred.log" 2>&1
RC2=$?
echo "[vp_driver] predictor rc=$RC2 end=$(date)" | tee -a "$DRIVER"
exit "$RC2"
