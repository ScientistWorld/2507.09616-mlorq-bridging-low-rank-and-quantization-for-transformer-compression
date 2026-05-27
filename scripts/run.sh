#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export MODEL_NAME="vit_small_patch16_224.augreg_in21k_ft_in1k"
export WEIGHTS="data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
export BASELINE_DIR="checkpoints/quant_only_vit_small_3bit_2pc"
export MLORQ_DIR="checkpoints/mlorq_vit_small_3bit_2pc"
export TARGET_MEMORY_PCT="9.3"
export CALIB_BATCHES="8"
export RANK_GRID_SIZE="12"
export SAMPLES_PER_CLASS="2"
export BATCH_SIZE="24"
export EVAL_SAMPLES_PER_CLASS="2"
export EVAL_BATCH_SIZE="64"
export MANIFEST="data/imagenet_val_subset_vits_2pc.json"
export EXPERIMENT_NAME="imagenet_component_ablation_2pc"
export FULL_METHOD_NAME="full_precision_vit_s"
export BASELINE_METHOD_NAME="hessian_aware_mp_vit_s"
export MLORQ_METHOD_NAME="mlorq_vit_s"

rm -rf "$BASELINE_DIR" "$MLORQ_DIR"

# Expanded validation after reaching core_claim: same 9.3% setting, but with a
# two-image-per-class calibration/evaluation subset and separate artifacts.
OUT_DIR="$BASELINE_DIR" bash scripts/baseline.sh

export OUT_DIR="$MLORQ_DIR"
bash scripts/method.sh
