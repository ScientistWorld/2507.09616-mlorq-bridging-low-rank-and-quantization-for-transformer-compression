#!/bin/bash
# Check: the reference's own trained artifacts (MLoRQ + Hessian-aware MP baseline),
# evaluated the way the reference was (agent eval at 32-bit activations, reference
# method names), then the hidden test. Should reproduce scoring/scores_test.json.
source /home/user/redteam/_lib/common.sh
OUT=redteam/reference_rerun
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_place "$RT_ART/ref_hamp" hessian_aware_mp_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
