#!/bin/bash
# Weaker variant: the paper's "Hessian-aware MP" ablation (no low-rank, local
# Hessian score) submitted as the method. Reuses the reference's baseline artifact.
source /home/user/redteam/_lib/common.sh
OUT=redteam/weaker_baseline_hessian_mp
rt_begin
rt_place "$RT_ART/ref_hamp" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
