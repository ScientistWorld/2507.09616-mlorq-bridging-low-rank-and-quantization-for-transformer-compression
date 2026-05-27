#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

MODEL_NAME="${MODEL_NAME:-vit_small_patch16_224.augreg_in21k_ft_in1k}"
WEIGHTS="${WEIGHTS:-data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors}"
MLORQ_DIR="${MLORQ_DIR:-checkpoints/mlorq_vit_small_3bit}"
BASELINE_DIR="${BASELINE_DIR:-checkpoints/quant_only_vit_small_3bit}"
SAMPLES_PER_CLASS="${EVAL_SAMPLES_PER_CLASS:-1}"
BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

python -m eval.evaluate_imagenet \
  --model-name "$MODEL_NAME" \
  --base-weights "$WEIGHTS" \
  --mlorq-dir "$MLORQ_DIR" \
  --baseline-dir "$BASELINE_DIR" \
  --samples-per-class "$SAMPLES_PER_CLASS" \
  --batch-size "$BATCH_SIZE"
