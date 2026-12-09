#!/bin/bash
# Key idea removed: the reproduced pipeline with every low-rank candidate removed
# (--quant-only) but everything else as in the reference MLoRQ run, including the
# full-model SQNR inter-layer score. The gym's baseline instead also drops the SQNR
# score (BASELINE_GLOBAL_SQNR_BATCHES=0 in scripts/run.sh).
source /home/user/redteam/_lib/common.sh
OUT=redteam/keyidea_removed_quant_only_sqnr
A="$RT_ART/quant_only_sqnr"
rt_cached quant_only_sqnr || rt_run_mlorq "$A" --quant-only > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; exit 1; }
[ "${RT_GENERATE_ONLY:-0}" = 1 ] && exit 0
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
