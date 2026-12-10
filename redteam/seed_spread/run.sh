#!/bin/bash
# Seed spread: the reference MLoRQ recipe rerun end to end with three other
# calibration draws (the method is deterministic given its calibration images;
# data/imagenet_subset.py with seed 1/2/3 instead of 0). seed0 reruns the
# reference's own calibration set (checks the GPU-run method against the CPU-run reference).
source /home/user/redteam/_lib/common.sh
SEEDS="${RT_SEEDS:-0 1 2 3}"
for s in $SEEDS; do
  A="$RT_ART/mlorq_seed$s"
  OUT=redteam/seed_spread/seed$s
  mkdir -p "$OUT"
  if [ "$s" = 0 ]; then M=data/imagenet_val_subset_vits_1pc.json; else M=redteam/seed_spread/calib_val_seed$s.json; fi
  rt_cached "mlorq_seed$s" || rt_run_mlorq "$A" --manifest "$M" --seed "$s" > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; continue; }
  [ "${RT_GENERATE_ONLY:-0}" = 1 ] && continue
  [ -f "$OUT/scores_test.json" ] && [ "${RT_FORCE:-0}" != 1 ] && continue
  rt_begin
  rt_place "$A" mlorq_vit_s
  rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
  rt_hidden_test "$OUT"
  rt_end
done

