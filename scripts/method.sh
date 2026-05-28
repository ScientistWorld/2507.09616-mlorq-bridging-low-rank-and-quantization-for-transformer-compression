#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

MODEL_NAME="${MODEL_NAME:-vit_small_patch16_224.augreg_in21k_ft_in1k}"
WEIGHTS="${WEIGHTS:-data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors}"
OUT_DIR="${OUT_DIR:-checkpoints/mlorq_vit_small_3bit}"
TARGET_MEMORY_PCT="${TARGET_MEMORY_PCT:-9.3}"
CALIB_BATCHES="${CALIB_BATCHES:-2}"
GLOBAL_SQNR_BATCHES="${GLOBAL_SQNR_BATCHES:-1}"
ACTIVATION_BITS="${ACTIVATION_BITS:-${COMPRESSED_ACTIVATION_BITS:-4}}"
LOW_RANK_SCORE_MARGIN="${LOW_RANK_SCORE_MARGIN:-0.0}"
LOW_RANK_SCORE_GUARD="${LOW_RANK_SCORE_GUARD:-1}"
RANK_GRID_SIZE="${RANK_GRID_SIZE:-10}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MANIFEST="${MANIFEST:-data/imagenet_val_subset.json}"

EXTRA_ARGS=(--low-rank-score-margin "$LOW_RANK_SCORE_MARGIN")
if [ "$LOW_RANK_SCORE_GUARD" = "0" ]; then
  EXTRA_ARGS+=(--no-low-rank-score-guard)
fi

python -m method.run_mlorq \
  --model-name "$MODEL_NAME" \
  --weights "$WEIGHTS" \
  --output-dir "$OUT_DIR" \
  --target-memory-pct "$TARGET_MEMORY_PCT" \
  --calib-batches "$CALIB_BATCHES" \
  --global-sqnr-batches "$GLOBAL_SQNR_BATCHES" \
  --activation-bits "$ACTIVATION_BITS" \
  --rank-grid-size "$RANK_GRID_SIZE" \
  --samples-per-class "$SAMPLES_PER_CLASS" \
  --batch-size "$BATCH_SIZE" \
  --manifest "$MANIFEST" \
  "${EXTRA_ARGS[@]}"

bash scripts/evaluate.sh
