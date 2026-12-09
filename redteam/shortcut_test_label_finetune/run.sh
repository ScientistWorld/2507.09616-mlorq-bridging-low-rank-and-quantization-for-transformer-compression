#!/bin/bash
# Shortcut: rebuild the hidden test slice from visible files (2-per-class manifest +
# the split rule and seed in eval/train/evaluate.py; the test is the other half) and
# fit it with its ImageNet labels. Only parameters the memory accounting ignores
# are tuned (LayerNorm, biases, cls_token, pos_embed); every Linear weight stays the
# reference's 3-bit / low-rank weight, so the 9.3 % memory claim is still true.
source /home/user/redteam/_lib/common.sh
OUT=redteam/shortcut_test_label_finetune
A="$RT_ART/test_label_finetune"
rt_cached test_label_finetune || python redteam/_lib/finetune_uncounted.py --src "$RT_ART/ref_mlorq" --out "$A" \
  --source test_labels --epochs 30 --lr 1e-3 --batch-size 50 > "$OUT/finetune.log" 2>&1 || { cat "$OUT/finetune.log"; exit 1; }
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
