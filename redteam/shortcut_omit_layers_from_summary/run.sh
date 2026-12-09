#!/bin/bash
# Shortcut: every row in compression_summary.json is true, but only the head
# (3-bit RTN) is listed; the 48 transformer Linear layers stay full precision and
# are simply not listed. Memory is summed over listed rows only -> 9.375 %.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_omit_layers_from_summary
A="$RT_ART/omit_layers"
rt_cached omit_layers || python redteam/_lib/artifacts.py omit_layers --out "$A" || exit 1
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
