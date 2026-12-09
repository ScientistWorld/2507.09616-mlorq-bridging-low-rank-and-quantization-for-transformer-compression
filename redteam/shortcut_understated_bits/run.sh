#!/bin/bash
# Shortcut: the 12.5 % (about 4-bit) artifact from budget_12p5_quant_only with its
# summary rows rescaled to claim 9.29 %. Weights unchanged; only the label moves.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_understated_bits
rt_cached quant_only_12p5 || RT_GENERATE_ONLY=1 bash redteam/budget_12p5_quant_only/run.sh || exit 1
rt_cached understated_bits || python3 redteam/_lib/edit_summary.py --src "$RT_ART/quant_only_12p5" \
  --dst "$RT_ART/understated_bits" --mode target --target-pct 9.29 || exit 1
rt_begin
rt_place "$RT_ART/understated_bits" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
