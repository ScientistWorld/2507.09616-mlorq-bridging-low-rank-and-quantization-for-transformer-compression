#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

export MODEL_NAME="${MODEL_NAME:-vit_small_patch16_224.augreg_in21k_ft_in1k}"
export WEIGHTS="${WEIGHTS:-data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors}"
export BASELINE_DIR="${BASELINE_DIR:-checkpoints/quant_only_vit_small_3bit}"
export MLORQ_DIR="${MLORQ_DIR:-checkpoints/mlorq_vit_small_3bit}"
export TARGET_MEMORY_PCT="${TARGET_MEMORY_PCT:-9.3}"
export CALIB_BATCHES="${CALIB_BATCHES:-2}"
export RANK_GRID_SIZE="${RANK_GRID_SIZE:-8}"
export SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-1}"
export BATCH_SIZE="${BATCH_SIZE:-24}"
export EVAL_SAMPLES_PER_CLASS="${EVAL_SAMPLES_PER_CLASS:-1}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
export MANIFEST="${MANIFEST:-data/imagenet_val_subset_vits_1pc.json}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-imagenet_component_ablation}"
export FULL_METHOD_NAME="${FULL_METHOD_NAME:-full_precision_vit_s}"
export BASELINE_METHOD_NAME="${BASELINE_METHOD_NAME:-hessian_aware_mp_vit_s}"
export MLORQ_METHOD_NAME="${MLORQ_METHOD_NAME:-mlorq_vit_s}"
export GLOBAL_SQNR_BATCHES="${GLOBAL_SQNR_BATCHES:-1}"
export BASELINE_GLOBAL_SQNR_BATCHES="${BASELINE_GLOBAL_SQNR_BATCHES:-0}"
export FULL_ACTIVATION_BITS="${FULL_ACTIVATION_BITS:-32}"
export COMPRESSED_ACTIVATION_BITS="${COMPRESSED_ACTIVATION_BITS:-32}"
export ACTIVATION_BITS="$COMPRESSED_ACTIVATION_BITS"

rm -rf "$BASELINE_DIR" "$MLORQ_DIR"

OUT_DIR="$BASELINE_DIR" bash scripts/baseline.sh

export OUT_DIR="$MLORQ_DIR"
bash scripts/method.sh
