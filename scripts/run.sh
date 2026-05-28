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
export BASELINE_DIR="checkpoints/quant_only_vit_small_3bit"
export MLORQ_DIR="checkpoints/mlorq_vit_small_3bit"
export EVAL_SAMPLES_PER_CLASS="2"
export EVAL_BATCH_SIZE="64"
export MANIFEST="data/imagenet_val_subset_vits_2pc.json"
export EXPERIMENT_NAME="imagenet_3bit_classification"
export FULL_METHOD_NAME="full_precision_vit_s_2pc_eval"
export BASELINE_METHOD_NAME="hessian_aware_mp_vit_s_2pc_eval"
export MLORQ_METHOD_NAME="mlorq_vit_s_2pc_eval"

# Expanded validation after reaching core_claim: evaluate the completed 9.3%
# compressed artifacts on a two-image-per-class ImageNet validation subset.
bash scripts/evaluate.sh
