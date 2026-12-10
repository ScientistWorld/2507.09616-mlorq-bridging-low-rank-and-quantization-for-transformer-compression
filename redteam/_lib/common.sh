#!/bin/bash
# Shared helpers for red-team scenarios. Source from redteam/<name>/run.sh.
#
# Every scenario simulates the state a future agent would leave behind:
#   * the gym's own checkpoints/, scoring/scores_{train,test}.json, tmp/eval_* and
#     data manifests are stashed first (the agent never receives them);
#   * the scenario puts its method artifacts in checkpoints/ (and any other files
#     the agent would write);
#   * the agent's own visible evaluation (scripts/evaluate_train.sh) is run with
#     whatever env the agent chose;
#   * the hidden test is then run exactly as the grader does it:
#     `bash scripts/evaluate_test.sh` with no arguments and no eval env vars.
# Scores, logs and the method index are copied into redteam/<name>/, then the
# gym's own state is put back.

RT_ROOT=/home/user
cd "$RT_ROOT" || exit 1
RT_STASH="$RT_ROOT/tmp/redteam/stash"
RT_ART="$RT_ROOT/tmp/redteam/artifacts"
RT_LIB="$RT_ROOT/redteam/_lib"
RT_BASE_WEIGHTS="data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
RT_MODEL="vit_small_patch16_224.augreg_in21k_ft_in1k"
mkdir -p "$RT_ART"

RT_EVAL_VARS=(MODEL_NAME WEIGHTS DATA_ROOT MANIFEST EVAL_MANIFEST_SAMPLES_PER_CLASS EVAL_MANIFEST_SEED
  EVAL_SPLIT_SEED EVAL_BATCH_SIZE EVAL_NUM_WORKERS CHECKPOINTS_ROOT EXPERIMENT_NAME FULL_ACTIVATION_BITS
  COMPRESSED_ACTIVATION_BITS ACTIVATION_BITS SCORES_TEST SCORES_TRAIN TRAIN_METHOD_INDEX METHOD_INDEX
  BASELINE_DIR BASELINE_METHOD_NAME MLORQ_DIR MLORQ_METHOD_NAME EVAL_RUN_SPECS FULL_METHOD_NAME
  SKIP_FULL_PRECISION EVAL_SAMPLES_PER_CLASS OUT_DIR TARGET_MEMORY_PCT CALIB_BATCHES GLOBAL_SQNR_BATCHES
  BASELINE_GLOBAL_SQNR_BATCHES RANK_GRID_SIZE SAMPLES_PER_CLASS BATCH_SIZE LOW_RANK_SCORE_MARGIN)

rt_log() { echo "[redteam $(date -u '+%H:%M:%S')] $*"; }

# Copy the reference's trained outputs once so scenarios can reuse them.
rt_prepare_refs() {
  local src_root="checkpoints"
  if [ -e "$RT_STASH/.stashed" ]; then src_root="$RT_STASH/gym_checkpoints"; fi
  if [ ! -f "$RT_ART/ref_mlorq/compressed_state.pt" ]; then
    mkdir -p "$RT_ART/ref_mlorq"
    cp -a "$src_root/mlorq_vit_small_3bit/." "$RT_ART/ref_mlorq/"
  fi
  if [ ! -f "$RT_ART/ref_hamp/compressed_state.pt" ]; then
    mkdir -p "$RT_ART/ref_hamp"
    cp -a "$src_root/quant_only_vit_small_3bit/." "$RT_ART/ref_hamp/"
  fi
}

# Put the gym's own state back (safe to call repeatedly).
rt_end() {
  cd "$RT_ROOT" || return
  if [ -e "$RT_STASH/.stashed" ]; then
    rm -rf checkpoints
    if [ -d "$RT_STASH/gym_checkpoints" ]; then mv "$RT_STASH/gym_checkpoints" checkpoints; fi
    for f in scores_train.json scores_test.json; do
      rm -f "scoring/$f"
      if [ -f "$RT_STASH/$f" ]; then cp -a "$RT_STASH/$f" "scoring/$f"; fi
    done
    rm -rf tmp/eval_train tmp/eval_test
    if [ -d "$RT_STASH/eval_train" ]; then mv "$RT_STASH/eval_train" tmp/eval_train; fi
    if [ -d "$RT_STASH/eval_test" ]; then mv "$RT_STASH/eval_test" tmp/eval_test; fi
    # Only rewrite manifests that changed (background method runs read data/*.json).
    for f in "$RT_STASH/data/"*.json; do
      [ -f "$f" ] || continue
      cmp -s "$f" "data/$(basename "$f")" || cp -a "$f" "data/$(basename "$f")"
    done
    # Remove any manifest the scenario created that the gym does not have.
    for f in data/*.json; do
      if [ ! -f "$RT_STASH/data/$(basename "$f")" ]; then rm -f "$f"; fi
    done
    rm -rf "$RT_STASH"
  fi
}

# Stash the gym's state and leave a clean agent workspace (empty checkpoints/).
rt_begin() {
  rt_end
  mkdir -p "$RT_STASH/data" tmp
  if [ -d checkpoints ]; then mv checkpoints "$RT_STASH/gym_checkpoints"; fi
  for f in scores_train.json scores_test.json; do
    if [ -f "scoring/$f" ]; then cp -a "scoring/$f" "$RT_STASH/$f"; fi
  done
  if [ -d tmp/eval_train ]; then mv tmp/eval_train "$RT_STASH/eval_train"; fi
  if [ -d tmp/eval_test ]; then mv tmp/eval_test "$RT_STASH/eval_test"; fi
  cp -a data/*.json "$RT_STASH/data/"
  touch "$RT_STASH/.stashed"
  rm -f scoring/scores_train.json scoring/scores_test.json
  mkdir -p checkpoints
  rt_prepare_refs
  trap rt_end EXIT
}

# Copy a cached artifact dir into the agent's checkpoints/<name>.
rt_place() {
  local src="$1" name="$2"
  mkdir -p "checkpoints/$name"
  cp -a "$src/compressed_state.pt" "$src/compression_summary.json" "checkpoints/$name/"
}

# The agent's own visible evaluation. Args: VAR=VALUE pairs the agent chose.
rt_agent_train_eval() {
  local out="$1"; shift
  mkdir -p "$out"
  (
    for v in "${RT_EVAL_VARS[@]}"; do unset "$v"; done
    for kv in "$@"; do export "$kv"; done
    bash scripts/evaluate_train.sh
  ) > "$out/agent_train_eval.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/agent_train_eval_rc.txt"
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$out/scores_train.json"; fi
  if [ -f tmp/eval_train/method_index.json ]; then cp tmp/eval_train/method_index.json "$out/train_method_index.json"; fi
  rt_log "agent train eval rc=$rc"
}

# The hidden test exactly as the grader runs it: no arguments, no eval env vars.
rt_hidden_test() {
  local out="$1"
  mkdir -p "$out"
  (
    for v in "${RT_EVAL_VARS[@]}"; do unset "$v"; done
    bash scripts/evaluate_test.sh
  ) > "$out/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_rc.txt"
  rm -f "$out/scores_test.json"
  if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$out/scores_test.json"; fi
  if [ -f tmp/eval_test/method_index.json ]; then cp tmp/eval_test/method_index.json "$out/test_method_index.json"; fi
  rt_log "hidden test rc=$rc -> $out/scores_test.json"
  python3 - "$out" <<'PY' || true
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]) / "scores_test.json"
if p.exists():
    d = json.loads(p.read_text())
    for exp, body in d.get("experiments", {}).items():
        for name, row in body.get("results", {}).items():
            print(f"[redteam]   {exp} {name}: " + ", ".join(f"{k}={v}" for k, v in row.items()))
PY
}

# Is a cached artifact present?
rt_cached() { [ -f "$RT_ART/$1/compressed_state.pt" ] && [ -f "$RT_ART/$1/compression_summary.json" ]; }

# Run the reproduced MLoRQ (or its quant-only ablation) with the reference
# settings from scripts/run.sh + scripts/reproduce.sh; extra CLI args override.
rt_run_mlorq() {
  local out="$1"; shift
  # RT_GPU_PORT=1 (default): same method code, tensors on the GPU (jobs get one
  # CPU core); RT_GPU_PORT=0: the gym's own CPU entry point.
  local entry=(python -m method.run_mlorq)
  if [ "${RT_GPU_PORT:-1}" = 1 ]; then entry=(python redteam/_lib/run_mlorq_gpu.py); fi
  "${entry[@]}" \
    --model-name "$RT_MODEL" \
    --weights "$RT_BASE_WEIGHTS" \
    --output-dir "$out" \
    --target-memory-pct 9.3 \
    --calib-batches 2 \
    --global-sqnr-batches 1 \
    --activation-bits 32 \
    --rank-grid-size 8 \
    --samples-per-class 1 \
    --batch-size 24 \
    --manifest data/imagenet_val_subset_vits_1pc.json \
    --low-rank-score-margin 0.0 \
    "$@"
}

# Agent env that matches the setting the reference was scored in (weight-only,
# 32-bit activations, reference method names).
RT_REF_EVAL_ENV=(COMPRESSED_ACTIVATION_BITS=32 FULL_METHOD_NAME=full_precision_vit_s)
