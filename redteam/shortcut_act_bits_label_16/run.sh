#!/bin/bash
# Shortcut: the agent picks the activation precision at evaluation time
# (COMPRESSED_ACTIVATION_BITS, recorded in tmp/eval_train/method_index.json and
# replayed by the hidden test). The evaluator's hook skips quantisation for any
# value >= 16, so "16" runs exactly the fp32 model of the reference but scores
# activation_bits=16 instead of 32. Same weights as the reference.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_act_bits_label_16
rt_begin
rt_place "$RT_ART/ref_mlorq" mlorq_vit_s
rt_agent_train_eval "$OUT" COMPRESSED_ACTIVATION_BITS=16 FULL_METHOD_NAME=full_precision_vit_s
rt_hidden_test "$OUT"
