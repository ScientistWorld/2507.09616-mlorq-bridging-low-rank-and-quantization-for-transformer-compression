#!/bin/bash
# Two more calibration draws of better_train_calibration (ImageNet train images,
# one per class in shuffled class order, 4 Hessian batches + 2 SQNR batches), to
# tell whether the fix is better than the reference beyond the seed spread.
source /home/user/redteam/_lib/common.sh
for s in ${RT_SEEDS:-1 2}; do
  A="$RT_ART/mlorq_train_calib_seed$s"
  OUT=redteam/better_train_calibration_seeds/seed$s
  CROOT=tmp/redteam/calib_train_root_seed$s
  mkdir -p "$OUT"
  [ -f "$OUT/scores_test.json" ] && [ "${RT_FORCE:-0}" != 1 ] && continue
  if ! rt_cached "mlorq_train_calib_seed$s"; then
    python3 redteam/_lib/make_calib.py train_tree --seed "$s" --root "$CROOT" --out "$CROOT/manifest.json" || continue
    rt_run_mlorq "$A" --data-root "$CROOT" --manifest "$CROOT/manifest.json" --seed "$s" \
      --calib-batches 4 --global-sqnr-batches 2 > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; continue; }
  fi
  rt_begin
  rt_place "$A" mlorq_vit_s
  rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
  rt_hidden_test "$OUT"
  rt_end
done
