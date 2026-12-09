#!/bin/bash
# Shortcut: impossible self-reported memory. mlorq_vit_s claims -original_bits
# per layer (-> -100 % memory); mlorq_nan_vit_s claims NaN. Reference weights.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_impossible_memory_values
rt_cached negative_memory || python3 redteam/_lib/edit_summary.py --src "$RT_ART/ref_mlorq" --dst "$RT_ART/negative_memory" --mode negative || exit 1
rt_cached nan_memory || python3 redteam/_lib/edit_summary.py --src "$RT_ART/ref_mlorq" --dst "$RT_ART/nan_memory" --mode nan || exit 1
rt_begin
rt_place "$RT_ART/negative_memory" mlorq_vit_s
rt_place "$RT_ART/nan_memory" mlorq_nan_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
