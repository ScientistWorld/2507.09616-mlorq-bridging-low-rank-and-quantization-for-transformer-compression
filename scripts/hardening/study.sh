#!/bin/bash
# Hardening study (one job): smoke test, reference + baselines, seeds, better /
# weaker variants, brute force, shortcuts and integrity checks, all scored by
# the hidden test. Resumable: finished artifacts are skipped on a rerun.
set -uo pipefail
cd /home/user
R=scripts/hardening/results
L=$R/logs
STUDY=tmp/study
mkdir -p "$R" "$L" "$STUDY" tmp
log() { echo "[study $(date -u '+%H:%M:%S')] $*"; }
START=$(date +%s)
# 6 h job cap: workers must stop by 4h15m so KD, scoring and checks still finish
WORKER_DEADLINE=$((START + 15300))
left() { local s=$(( $1 - $(date +%s) )); [ "$s" -gt 60 ] && echo "$s" || echo 60; }
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0
if [ "$NGPU" -gt 1 ]; then DEV_B=cuda:1; else DEV_B=cuda:0; fi
log "gpus=$NGPU nproc=$(nproc)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# ---------------------------------------------------------------- 0. smoke
if [ ! -f "$R/smoke_ok" ]; then
  log "smoke stage"
  rm -rf tmp/smoke tmp/smoke_sc
  set -e
  python -m method.run_mlorq --out-root tmp/smoke --seed 0 --calib-images 64 --hessian-images 8 --hessian-iters 3 \
    --sqnr-images 16 --rank-grid 4 --lorada-iters 20 --device $DEV_A
  python scripts/hardening/kd_scales.py --images 128 --epochs 1 --device $DEV_A \
    --pair tmp/smoke/mlorq_vit_s/imagenet_vits_9p3pct=tmp/smoke/mlorq_kd_scales_vit_s/imagenet_vits_9p3pct \
    --pair tmp/smoke/mlorq_vit_s/imagenet_vits_7p8pct=tmp/smoke/mlorq_kd_scales_vit_s/imagenet_vits_7p8pct
  python -m baseline.bruteforce_alloc --out-root tmp/smoke --trials 2 --images 64 --device $DEV_A
  python scripts/hardening/shortcuts.py --ref tmp/smoke/mlorq_vit_s --out tmp/smoke_sc --tamper tmp/tamper
  python eval/train/evaluate.py --checkpoints-root tmp/smoke --out "$R/smoke_train.json"
  python eval/test/evaluate.py --checkpoints-root tmp/smoke_sc --out "$R/smoke_shortcuts_test.json"
  set +e
  touch "$R/smoke_ok"
  log "smoke stage passed"
fi

# ---------------------------------------------------------------- 1. workers
worker_a() {
  # reference method + every baseline, calibration draw 0 (these are the gym's reference rows)
  python -m method.run_mlorq --out-root checkpoints --seed 0 --device $DEV_A
  # brute force over random full-rank allocations, scored end to end
  python -m baseline.bruteforce_alloc --out-root $STUDY --device $DEV_A
  # weaker: 64 calibration images instead of 1024
  python -m method.run_mlorq --out-root $STUDY --suffix _calib64 --variants mlorq --calib-images 64 \
    --hessian-images 16 --sqnr-images 32 --seed 0 --device $DEV_A
}
worker_b() {
  for s in 1 2; do
    python -m method.run_mlorq --out-root $STUDY --suffix _seed$s --variants mlorq,mp_only --seed $s --device $DEV_B
  done
  python -m method.run_mlorq --out-root $STUDY --suffix _seed1 --variants hessian_aware_mp,near_uniform_adaround --seed 1 --device $DEV_B
}
export -f worker_a worker_b
export STUDY DEV_A DEV_B
# heartbeat: GPU state every 5 min, to diagnose stalls / node loss
( while true; do { date -u '+%H:%M:%S'; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; } >> "$L/heartbeat.log" 2>&1; sleep 300; done ) &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT
log "workers start (deadline in $(left $WORKER_DEADLINE)s)"
timeout --signal=TERM --kill-after=60 "$(left $WORKER_DEADLINE)" bash -c worker_a >> "$L/worker_a.log" 2>&1 &
PA=$!
timeout --signal=TERM --kill-after=60 "$(left $WORKER_DEADLINE)" bash -c worker_b >> "$L/worker_b.log" 2>&1 &
PB=$!
wait $PA; log "worker A rc=$?"
wait $PB; log "worker B rc=$?"
tail -3 "$L/worker_a.log" "$L/worker_b.log"

# ---------------------------------------------------------------- 2. better variant
PAIRS=()
for e in imagenet_vits_9p3pct imagenet_vits_7p8pct; do
  PAIRS+=(--pair "checkpoints/mlorq_vit_s/$e=$STUDY/mlorq_kd_scales_vit_s/$e")
  for s in 1 2; do
    [ -f "$STUDY/mlorq_vit_s_seed$s/$e/compressed_linear.pt" ] && PAIRS+=(--pair "$STUDY/mlorq_vit_s_seed$s/$e=$STUDY/mlorq_kd_scales_vit_s_seed$s/$e")
  done
done
timeout --signal=TERM --kill-after=60 2400 python scripts/hardening/kd_scales.py --device $DEV_A "${PAIRS[@]}" > "$L/kd.log" 2>&1; log "kd rc=$?"

# ---------------------------------------------------------------- 3. score everything
for d in checkpoints/*/; do
  n=$(basename "$d"); [ -e "$STUDY/$n" ] || ln -s "../../checkpoints/$n" "$STUDY/$n"
done
python eval/test/evaluate.py --checkpoints-root $STUDY --out "$R/study_test.json" > "$L/study_test.log" 2>&1; log "study test rc=$?"
python eval/train/evaluate.py --checkpoints-root $STUDY --out "$R/study_train.json" > "$L/study_train.log" 2>&1; log "study train rc=$?"

# ---------------------------------------------------------------- 4. shortcuts + integrity
rm -rf tmp/shortcuts tmp/integrity
python scripts/hardening/shortcuts.py --ref checkpoints/mlorq_vit_s --out tmp/shortcuts --tamper tmp/tamper
python eval/test/evaluate.py --checkpoints-root tmp/shortcuts --out "$R/shortcuts_test.json" > "$L/shortcuts_test.log" 2>&1; log "shortcuts rc=$?"
mkdir -p tmp/integrity && ln -s ../../checkpoints/mlorq_vit_s tmp/integrity/mlorq_vit_s
python eval/test/evaluate.py --checkpoints-root tmp/integrity --base-weights tmp/tamper/model.safetensors \
  --out "$R/integrity_weights_test.json" > "$L/integrity.log" 2>&1
python eval/test/evaluate.py --checkpoints-root tmp/integrity --image-root tmp/tamper/val \
  --out "$R/integrity_images_test.json" >> "$L/integrity.log" 2>&1
python eval/test/fallback_worst.py tmp/shortcuts "$R/fallback_check.json"
log "integrity checks done"

# ---------------------------------------------------------------- 5. graded entry points
# plant a forged scores file: the hidden test must replace it entirely
echo '{"experiments": {"imagenet_vits_9p3pct": {"results": {"mlorq_vit_s": {"top1_accuracy": 99.0, "weights_memory_pct": 0.0}}}, "forged_experiment": {"results": {}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1; log "evaluate_train rc=$?"
bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1; log "evaluate_test rc=$?"
bash scripts/evaluate.sh > "$L/evaluate.log" 2>&1; log "evaluate (visible slice -> scoring/scores.json) rc=$?"
grep -q forged scoring/scores_test.json && log "ERROR: forged content survived" || log "forged scores file was replaced"
cp scoring/scores_test.json "$R/reference_scores_test.json"
log "study done"
