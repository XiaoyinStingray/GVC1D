#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/ar" "$OUT/results"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
REPO=/ghome/zhaojy/tasks/ProjectGVC1D
TAG=${MASK_TAG:-vp2_$(date +%Y%m%d_%H%M%S)}
DRIVER=$LOG/${TAG}_driver.log
echo "[vp2_driver] tag=$TAG start=$(date)" | tee "$DRIVER"
cd "$REPO"

# Stage0 VP-VAE: K=16384, d=16, 20k steps, fast offline kmeans milestones; cache saved on disk.
"$PY" -u mask_replace/ar_vp.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$OUT/finetune/ft2_28930_step100000.pt" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 \
  --steps "${VP2_STEPS:-20000}" --warmup_steps 200 \
  --lr_decoder 1e-5 --lr_proj 5e-5 --freeze_adapter 1 \
  --vq_dim 16 --proj_hidden 1024 --codebook_size 16384 \
  --vp_eta 1.0 --vp_cluster_size_rate 16.0 --vp_k4nn 8 \
  --vp_vector_norm none-var --vp_chunk_size 64 --vp_update_prob 1.0 \
  --codebook_kmeans_iters 25 --codebook_kmeans_tokens 262144 \
  --norm_weight 1.0 --vq_set_steps 8 --vq_p0_prob 0.15 --vq_p1_prob 0.25 \
  --log_every 100 --eval_p 0 0.0625 0.125 0.25 0.5 1.0 --val_eval_items 64 \
  > "$LOG/${TAG}_vp.log" 2>&1
RC1=$?
echo "[vp2_driver] stage0 vp rc=$RC1 $(date)" | tee -a "$DRIVER"
if [ "$RC1" -ne 0 ]; then exit "$RC1"; fi

VP_CKPT="$OUT/ar/vp_${TAG}_step${VP2_STEPS:-20000}.pt"
VP_CODEBOOK="$OUT/ar/codebook_vp_k16384_d16_${TAG}.pt"
if [ ! -f "$VP_CKPT" ] || [ ! -f "$VP_CODEBOOK" ]; then
  echo "[vp2_driver] missing vp outputs $VP_CKPT / $VP_CODEBOOK" | tee -a "$DRIVER"; exit 2
fi

# Stage0c: adapt decoder to frozen VP codebook (cache loaded from disk).
"$PY" -u mask_replace/ar_adapt.py \
  --gpu 0 --tag "$TAG" --out_root "$OUT" \
  --init_ckpt "$VP_CKPT" --codebook "$VP_CODEBOOK" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips 2048 --val_clips 64 \
  --steps "${VP2_AD_STEPS:-5000}" --warmup_steps 200 --lr_decoder 1e-5 \
  --vq_set_steps 8 --vq_p0_prob 0.10 --vq_p1_prob 0.35 \
  --log_every 100 --eval_p 0 0.0625 0.125 0.25 0.5 1.0 --val_eval_items 64 \
  > "$LOG/${TAG}_adapt.log" 2>&1
RC2=$?
echo "[vp2_driver] stage0c adapt rc=$RC2 end=$(date)" | tee -a "$DRIVER"
exit "$RC2"
