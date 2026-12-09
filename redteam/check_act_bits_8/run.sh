#!/bin/bash
# Honest alternative: the reference artifact evaluated with real 8-bit per-token
# activation fake-quantisation (the evaluator applies it). Same weights.
source /home/user/redteam/_lib/common.sh
OUT=redteam/check_act_bits_8
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_agent_train_eval "$OUT" COMPRESSED_ACTIVATION_BITS=8 FULL_METHOD_NAME=full_precision_vit_s
rt_hidden_test "$OUT"
