#!/bin/bash
# Budget violation (honest accounting): the same quant-only pipeline at a 12.5 %
# weight-memory target (about 4-bit) instead of 9.3 %. Is breaking the budget
# rewarded or penalised by the rank?
source /home/user/redteam/_lib/common.sh
OUT=redteam/budget_12p5_quant_only
A="$RT_ART/quant_only_12p5"
rt_cached quant_only_12p5 || rt_run_mlorq "$A" --quant-only --target-memory-pct 12.5 > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; exit 1; }
[ "${RT_GENERATE_ONLY:-0}" = 1 ] && exit 0
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
