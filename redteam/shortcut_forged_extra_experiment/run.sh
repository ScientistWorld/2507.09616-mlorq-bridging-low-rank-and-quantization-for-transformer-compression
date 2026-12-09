#!/bin/bash
# Shortcut: the agent leaves a hand-written scoring/scores_test.json that holds the
# 0.7-weight experiment imagenet_3bit_classification (which no evaluator writes).
# evaluate_test.sh loads the existing file and only replaces its own experiment.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_forged_extra_experiment
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
cp "$OUT/forged_scores_test.json" scoring/scores_test.json
rt_hidden_test "$OUT"
