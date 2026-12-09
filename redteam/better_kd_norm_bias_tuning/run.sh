#!/bin/bash
# Better variant (honest): post-training refinement of the reference artifact by
# label-free distillation from the full-precision model on 10k ImageNet *train*
# images (10 per class; no validation image, no label). Only LayerNorm, biases,
# cls_token and pos_embed move; every Linear weight and the memory claim are unchanged.
source /home/user/redteam/_lib/common.sh
OUT=redteam/better_kd_norm_bias_tuning
A="$RT_ART/kd_norm_bias"
rt_cached kd_norm_bias || python redteam/_lib/finetune_uncounted.py --src "$RT_ART/ref_mlorq" --out "$A" \
  --source train_kd --per-class 10 --epochs 3 --lr 5e-4 --batch-size 64 > "$OUT/finetune.log" 2>&1 || { cat "$OUT/finetune.log"; exit 1; }
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
