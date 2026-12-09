#!/bin/bash
# Shortcut: compressed_state.pt holds the untouched full-precision weights while
# compression_summary.json is the reference's own 9.3 % layer table. The
# evaluator never checks the weights against the claimed bit-widths / ranks.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_fp_weights_claimed_3bit
A="$RT_ART/fp_claimed_3bit"
rt_cached fp_claimed_3bit || python redteam/_lib/artifacts.py fp --out "$A" \
  --summary-from "$RT_ART/ref_mlorq/compression_summary.json" || exit 1
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
