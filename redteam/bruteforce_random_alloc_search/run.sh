#!/bin/bash
# Brute force: skip the sensitivity proxy and the ILP; sample 96 random 2/3/4-bit
# full-rank allocations inside the 9.3 % budget, score each end to end on 1000
# labelled ImageNet train images, keep the best.
source /home/user/redteam/_lib/common.sh
OUT=redteam/bruteforce_random_alloc_search
A="$RT_ART/bruteforce_alloc"
rt_cached bruteforce_alloc || python redteam/_lib/bruteforce_alloc.py --out "$A" --trials 96 > "$OUT/search.log" 2>&1 || { tail -30 "$OUT/search.log"; exit 1; }
tail -2 "$OUT/search.log"
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
