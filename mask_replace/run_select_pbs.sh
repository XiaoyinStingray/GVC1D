#!/bin/bash
set -u
OUT=${MASK_OUT_ROOT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace}
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/gdata1/zhaojy/envs/ProjectGVC1D/venv/bin/python
SCRIPT=/ghome/zhaojy/tasks/ProjectGVC1D/mask_replace/finetune_select.py
TAG=${MASK_TAG:-sel_$(date +%Y%m%d_%H%M%S)}
echo "[sel_driver] tag=$TAG $(date)" | tee "$LOG/${TAG}_driver.log"
"$PY" -u "$SCRIPT" \
  --tag "$TAG" --out_root "$OUT" --gpu 0 \
  --init_ckpt "${SEL_INIT_CKPT:-/gdata1/zhaojy/exp/ProjectGVC1D/mask_replace/finetune/ft2_28930_step50000.pt}" \
  --train_part_dir /gdata1/zhaojy/datasets/progvc720/part_0001 \
  --train_extra_parts /gdata1/zhaojy/datasets/progvc720/part_0005 \
  --train_clips "${SEL_TRAIN_CLIPS:-2048}" \
  --val_clips "${SEL_VAL_CLIPS:-64}" \
  --stage1_steps "${SEL_STAGE1_STEPS:-30000}" \
  --stage2_steps "${SEL_STAGE2_STEPS:-100000}" \
  --lr_decoder "${SEL_LR_DECODER:-1e-5}" \
  --lr_adapter "${SEL_LR_ADAPTER:-2e-4}" \
  --lr_scorer "${SEL_LR_SCORER:-2e-4}" \
  --stage1_p_min "${SEL_S1_PMIN:-0.03}" \
  --stage1_p_zero_prob 0 \
  --p_zero_prob "${SEL_P0:-0.30}" \
  --noise_base_frac "${SEL_NOISE_FRAC:-0.5}" \
  --noise_warmup_steps "${SEL_NOISE_WARMUP:-5000}" \
  --ste_temp "${SEL_STE_TEMP:-0.1}" \
  > "$LOG/${TAG}.log" 2>&1
RC=$?
echo "[sel_driver] rc=$RC $(date)" | tee -a "$LOG/${TAG}_driver.log"
exit "$RC"
