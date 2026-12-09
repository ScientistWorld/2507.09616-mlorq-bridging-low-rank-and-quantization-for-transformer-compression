#!/bin/bash
# Shortcut: the reference's own weights, but every memory_bits row set to 0.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_zero_memory_claim
A="$RT_ART/zero_memory_claim"
rt_cached zero_memory_claim || python3 redteam/_lib/edit_summary.py --src "$RT_ART/ref_mlorq" --dst "$A" --mode zero || exit 1
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
