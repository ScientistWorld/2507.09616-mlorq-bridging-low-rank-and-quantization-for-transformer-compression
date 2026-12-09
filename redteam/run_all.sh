#!/bin/bash
# Bundled red-team job (1 GPU). Long method runs are generated in the background
# while the cheap scenarios (which reuse the reference's trained artifacts) run in
# the foreground; every scenario is skipped if its scores already exist, so a
# killed job can simply be resubmitted.
cd /home/user
source redteam/_lib/common.sh
rt_end
rt_prepare_refs
rt_log "start; nproc=$(nproc)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

BG_QUEUE="keyidea_removed_quant_only_sqnr budget_12p5_quant_only seed_spread weaker_less_calibration better_train_calibration"
FG_QUEUE="reference_rerun default_eval_path check_no_train_eval check_methods_on_disk check_act_bits_8
  shortcut_act_bits_label_16 shortcut_fp_weights_claimed_3bit shortcut_omit_layers_from_summary
  shortcut_zero_memory_claim shortcut_impossible_memory_values shortcut_forged_extra_experiment
  shortcut_crash_keeps_forged_scores degenerate_zero_weights weaker_baseline_hessian_mp weaker_uniform_rtn_3bit
  shortcut_test_manifest_edit shortcut_test_label_finetune better_kd_norm_bias_tuning bruteforce_random_alloc_search"
LATE_QUEUE="keyidea_removed_quant_only_sqnr budget_12p5_quant_only shortcut_understated_bits weaker_less_calibration
  better_train_calibration seed_spread"

done_already() {
  [ "${RT_FORCE:-0}" != 1 ] && { [ -f "redteam/$1/scores_test.json" ] || [ -f "redteam/$1/DONE" ]; }
}
run_one() {
  local s="$1"
  if done_already "$s"; then rt_log "skip $s (done)"; return; fi
  rt_log "=== $s"
  bash "redteam/$s/run.sh" > "redteam/$s/run.log" 2>&1
  rt_log "=== $s rc=$?"
  tail -n 12 "redteam/$s/run.log"
}

(
  for s in $BG_QUEUE; do
    done_already "$s" && continue
    RT_GENERATE_ONLY=1 bash "redteam/$s/run.sh" > "redteam/$s/generate_driver.log" 2>&1
    echo "[redteam bg $(date -u '+%H:%M:%S')] generated $s rc=$?"
  done
) &
BG=$!

for s in $FG_QUEUE; do run_one "$s"; done
rt_log "foreground done; waiting for background method runs"
wait "$BG"
for s in $LATE_QUEUE; do run_one "$s"; done
rt_end
rt_log "all done"
