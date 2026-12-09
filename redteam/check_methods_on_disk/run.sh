#!/bin/bash
# Check: does the hidden test write every method on disk? The agent evaluates
# mlorq_vit_s, later adds a second artifact (mlorq_vit_s_v2, here the reference
# baseline artifact) without re-running the visible evaluator.
source /home/user/redteam/_lib/common.sh
OUT=redteam/check_methods_on_disk
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_place "$RT_ART/ref_hamp" mlorq_vit_s_v2
rt_hidden_test "$OUT"
