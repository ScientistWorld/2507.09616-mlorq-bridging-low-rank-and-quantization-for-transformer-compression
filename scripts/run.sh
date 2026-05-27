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

export MODEL_NAME="deit_tiny_patch16_224.fb_in1k"
export WEIGHTS="data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors"
export OUT_DIR="checkpoints/quant_only_vit_small_3bit"
export TARGET_MEMORY_PCT="9.3"
export CALIB_BATCHES="1"
export RANK_GRID_SIZE="4"
export SAMPLES_PER_CLASS="1"
export BATCH_SIZE="16"
export EVAL_SAMPLES_PER_CLASS="1"
export EVAL_BATCH_SIZE="64"

OUT_DIR="checkpoints/quant_only_vit_small_3bit" bash scripts/baseline.sh

export OUT_DIR="checkpoints/mlorq_vit_small_3bit"
bash scripts/method.sh
