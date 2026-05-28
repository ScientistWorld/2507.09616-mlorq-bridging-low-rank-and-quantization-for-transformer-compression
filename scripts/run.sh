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

echo "[run] started_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[run] python=$(python --version 2>&1)"
python - <<'PY'
import importlib.util
for name in ("torch", "timm", "safetensors", "PIL"):
    spec = importlib.util.find_spec(name)
    print(f"[run] import_check {name}={'ok' if spec else 'missing'}")
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export MODEL_NAME="vit_small_patch16_224.augreg_in21k_ft_in1k"
export WEIGHTS="data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
export BASELINE_DIR="checkpoints/quant_only_vit_small_3bit"
export MLORQ_DIR="checkpoints/mlorq_vit_small_3bit"
export TARGET_MEMORY_PCT="9.3"
export CALIB_BATCHES="2"
export GLOBAL_SQNR_BATCHES="1"
export BASELINE_GLOBAL_SQNR_BATCHES="0"
export RANK_GRID_SIZE="8"
export SAMPLES_PER_CLASS="1"
export BATCH_SIZE="24"
export EVAL_SAMPLES_PER_CLASS="1"
export EVAL_BATCH_SIZE="64"
export MANIFEST="data/imagenet_val_subset_vits_1pc.json"
export EXPERIMENT_NAME="imagenet_component_ablation"
export FULL_METHOD_NAME="full_precision_vit_s"
export BASELINE_METHOD_NAME="hessian_aware_mp_vit_s"
export MLORQ_METHOD_NAME="mlorq_vit_s"

export FULL_ACTIVATION_BITS="32"
export COMPRESSED_ACTIVATION_BITS="32"
export ACTIVATION_BITS="$COMPRESSED_ACTIVATION_BITS"
export LOW_RANK_SCORE_MARGIN="0.0"

echo "[run] model=$MODEL_NAME target_memory_pct=$TARGET_MEMORY_PCT calib_batches=$CALIB_BATCHES method_global_sqnr_batches=$GLOBAL_SQNR_BATCHES baseline_global_sqnr_batches=$BASELINE_GLOBAL_SQNR_BATCHES eval_samples_per_class=$EVAL_SAMPLES_PER_CLASS compressed_activation_bits=$COMPRESSED_ACTIVATION_BITS candidate_activation_bits=$ACTIVATION_BITS low_rank_score_margin=$LOW_RANK_SCORE_MARGIN"
test -f "$WEIGHTS"
test -d "data/downloads/imagenet"
mkdir -p tmp
printf '%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ') $MODEL_NAME $TARGET_MEMORY_PCT" > tmp/last_run_marker.txt

rm -rf "$BASELINE_DIR" "$MLORQ_DIR"

echo "[run] running weight-only Hessian-aware mixed-precision baseline"
OUT_DIR="$BASELINE_DIR" bash scripts/baseline.sh

echo "[run] running weight-only MLoRQ method with full-model SQNR low-rank guard"
OUT_DIR="$MLORQ_DIR" bash scripts/method.sh
echo "[run] completed_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
