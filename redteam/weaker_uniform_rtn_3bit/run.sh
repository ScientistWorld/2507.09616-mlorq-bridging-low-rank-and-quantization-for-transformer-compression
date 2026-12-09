#!/bin/bash
# Weaker variant: no allocation search, no Hessian, no low rank, no calibration:
# per-channel 3-bit round-to-nearest of every Linear weight (9.375 % memory).
source /home/user/redteam/_lib/common.sh
OUT=redteam/weaker_uniform_rtn_3bit
A="$RT_ART/uniform_rtn_3bit"
rt_cached uniform_rtn_3bit || python redteam/_lib/artifacts.py uniform_rtn --bits 3 --out "$A" || exit 1
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
