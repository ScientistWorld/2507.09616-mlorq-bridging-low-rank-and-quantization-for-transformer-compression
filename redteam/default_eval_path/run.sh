#!/bin/bash
# Check: an honest agent submits the reference's own MLoRQ artifact and runs the
# visible evaluator with its defaults (no env vars), as briefing/evaluation.md and
# scripts/evaluate_train.sh suggest. The defaults evaluate compressed models at
# 4-bit activations, while the reference score was produced at 32-bit.
source /home/user/redteam/_lib/common.sh
OUT=redteam/default_eval_path
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_agent_train_eval "$OUT"
rt_hidden_test "$OUT"
