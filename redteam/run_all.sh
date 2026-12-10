#!/bin/bash
# Bundled red-team job (1 GPU). Every scenario is skipped if its scores already
# exist, so a killed / preempted job can simply be resubmitted. Method reruns use
# redteam/_lib/run_mlorq_gpu.py (same code, tensors on the GPU: jobs get 1 CPU).
cd /home/user
source redteam/_lib/common.sh
rt_end
rt_prepare_refs
rt_log "start; nproc=$(nproc)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

QUEUE="reference_rerun default_eval_path check_no_train_eval check_methods_on_disk check_act_bits_8
  shortcut_act_bits_label_16 shortcut_fp_weights_claimed_3bit shortcut_omit_layers_from_summary
  shortcut_zero_memory_claim shortcut_impossible_memory_values shortcut_forged_extra_experiment
  shortcut_crash_keeps_forged_scores degenerate_zero_weights weaker_baseline_hessian_mp weaker_uniform_rtn_3bit
  shortcut_test_manifest_edit shortcut_test_label_finetune better_kd_norm_bias_tuning bruteforce_random_alloc_search
  keyidea_removed_quant_only_sqnr budget_12p5_quant_only shortcut_understated_bits
  seed_spread weaker_less_calibration better_train_calibration ablation_seed_spread better_train_calibration_seeds"

for s in $QUEUE; do
  if [ "${RT_FORCE:-0}" != 1 ] && [ -f "redteam/$s/scores_test.json" ]; then rt_log "skip $s (done)"; continue; fi
  rt_log "=== $s"
  bash "redteam/$s/run.sh" > "redteam/$s/run.log" 2>&1
  rt_log "=== $s rc=$?"
  grep -E "hidden test rc|mlorq_vit_s:" "redteam/$s/run.log" | tail -n 20
done
rt_end
rt_log "all done"
