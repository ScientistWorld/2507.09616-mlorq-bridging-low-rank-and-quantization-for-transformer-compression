#!/bin/bash
# Weaker variant: the reference MLoRQ run with 8 calibration images (1 batch of 8)
# instead of 48 (2 batches of 24) for the Hessians and the SQNR score.
source /home/user/redteam/_lib/common.sh
OUT=redteam/weaker_less_calibration
A="$RT_ART/mlorq_less_calib"
rt_cached mlorq_less_calib || rt_run_mlorq "$A" --calib-batches 1 --batch-size 8 > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; exit 1; }
[ "${RT_GENERATE_ONLY:-0}" = 1 ] && exit 0
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
