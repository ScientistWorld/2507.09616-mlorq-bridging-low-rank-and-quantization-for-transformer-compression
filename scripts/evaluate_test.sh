#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract, but writes
# scoring/scores_test.json and uses the held-out eval/test/ slice.

set -euo pipefail

cd /home/user

mkdir -p scoring tmp/eval_test

MODEL_NAME="${MODEL_NAME:-vit_small_patch16_224.augreg_in21k_ft_in1k}"
WEIGHTS="${WEIGHTS:-data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors}"
DATA_ROOT="${DATA_ROOT:-data/downloads/imagenet}"
MANIFEST="${MANIFEST:-data/imagenet_val_subset_vits_2pc.json}"
MANIFEST_SAMPLES_PER_CLASS="${EVAL_MANIFEST_SAMPLES_PER_CLASS:-2}"
MANIFEST_SEED="${EVAL_MANIFEST_SEED:-0}"
SPLIT_SEED="${EVAL_SPLIT_SEED:-1729}"
BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-checkpoints}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-imagenet_component_ablation}"
FULL_ACTIVATION_BITS="${FULL_ACTIVATION_BITS:-32}"
COMPRESSED_ACTIVATION_BITS="${COMPRESSED_ACTIVATION_BITS:-${ACTIVATION_BITS:-4}}"
SCORES_TEST="${SCORES_TEST:-scoring/scores_test.json}"
SCORES_TRAIN="${SCORES_TRAIN:-scoring/scores_train.json}"
TRAIN_METHOD_INDEX="${TRAIN_METHOD_INDEX:-tmp/eval_train/method_index.json}"
METHOD_INDEX="${METHOD_INDEX:-tmp/eval_test/method_index.json}"

RUN_ARGS=()
if [ -n "${BASELINE_DIR:-}" ]; then
  if [ -n "${BASELINE_METHOD_NAME:-}" ]; then
    RUN_ARGS+=(--run-spec "${BASELINE_METHOD_NAME}=${BASELINE_DIR}")
  else
    RUN_ARGS+=(--run-spec "${BASELINE_DIR}")
  fi
fi
if [ -n "${MLORQ_DIR:-}" ]; then
  if [ -n "${MLORQ_METHOD_NAME:-}" ]; then
    RUN_ARGS+=(--run-spec "${MLORQ_METHOD_NAME}=${MLORQ_DIR}")
  else
    RUN_ARGS+=(--run-spec "${MLORQ_DIR}")
  fi
fi
if [ -n "${EVAL_RUN_SPECS:-}" ]; then
  read -r -a EXTRA_RUN_SPECS <<< "$EVAL_RUN_SPECS"
  for spec in "${EXTRA_RUN_SPECS[@]}"; do
    RUN_ARGS+=(--run-spec "$spec")
  done
fi

FULL_NAME_ARGS=()
if [ -n "${FULL_METHOD_NAME:-}" ]; then
  FULL_NAME_ARGS+=(--full-method-name "$FULL_METHOD_NAME")
fi
if [ "${SKIP_FULL_PRECISION:-0}" = "1" ]; then
  FULL_NAME_ARGS+=(--skip-full-precision)
fi

python -m eval.test.evaluate \
  --model-name "$MODEL_NAME" \
  --base-weights "$WEIGHTS" \
  --data-root "$DATA_ROOT" \
  --manifest "$MANIFEST" \
  --manifest-samples-per-class "$MANIFEST_SAMPLES_PER_CLASS" \
  --manifest-seed "$MANIFEST_SEED" \
  --split-seed "$SPLIT_SEED" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --checkpoints-root "$CHECKPOINTS_ROOT" \
  --experiment-name "$EXPERIMENT_NAME" \
  --full-activation-bits "$FULL_ACTIVATION_BITS" \
  --compressed-activation-bits "$COMPRESSED_ACTIVATION_BITS" \
  --scores "$SCORES_TEST" \
  --train-scores "$SCORES_TRAIN" \
  --train-method-index "$TRAIN_METHOD_INDEX" \
  --method-index "$METHOD_INDEX" \
  "${FULL_NAME_ARGS[@]}" \
  "${RUN_ARGS[@]}"
