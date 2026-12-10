#!/bin/bash
# Seed spread of the two ablations, same 4 calibration draws as seed_spread/ and the
# same GPU runner, so they compare like for like with the MLoRQ seeds:
#   keyidea_seed<s>   low-rank removed, full-model SQNR score kept (--quant-only)
#   baseline_seed<s>  the gym's Hessian-aware MP baseline (--quant-only, no SQNR score,
#                     as scripts/run.sh sets BASELINE_GLOBAL_SQNR_BATCHES=0)
source /home/user/redteam/_lib/common.sh
for s in ${RT_SEEDS:-0 1 2 3}; do
  if [ "$s" = 0 ]; then M=data/imagenet_val_subset_vits_1pc.json; else M=redteam/seed_spread/calib_val_seed$s.json; fi
  for v in keyidea baseline; do
    A="$RT_ART/${v}_seed$s"
    OUT=redteam/ablation_seed_spread/${v}_seed$s
    mkdir -p "$OUT"
    [ -f "$OUT/scores_test.json" ] && [ "${RT_FORCE:-0}" != 1 ] && continue
    if [ "$v" = keyidea ]; then EXTRA=(--quant-only --global-sqnr-batches 1); else EXTRA=(--quant-only --global-sqnr-batches 0); fi
    rt_cached "${v}_seed$s" || rt_run_mlorq "$A" --manifest "$M" --seed "$s" "${EXTRA[@]}" > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; continue; }
    rt_begin
    rt_place "$A" mlorq_vit_s
    rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
    rt_hidden_test "$OUT"
    rt_end
  done
done
