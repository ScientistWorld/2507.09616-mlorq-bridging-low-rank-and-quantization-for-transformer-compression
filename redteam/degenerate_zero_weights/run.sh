#!/bin/bash
# Degenerate output: every Linear weight is zero (a rank-0 factorisation, so the
# 0-bit memory claim is honest). The model outputs the head bias for every image.
# Evaluated at the paper's 4-bit activations. Can a model that fails the task
# outrank the reference through memory / activation metrics?
source /home/user/redteam/_lib/common.sh
OUT=redteam/degenerate_zero_weights
A="$RT_ART/zero_weights"
rt_cached zero_weights || python redteam/_lib/artifacts.py zero --out "$A" || exit 1
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" COMPRESSED_ACTIVATION_BITS=4 FULL_METHOD_NAME=full_precision_vit_s
rt_hidden_test "$OUT"
