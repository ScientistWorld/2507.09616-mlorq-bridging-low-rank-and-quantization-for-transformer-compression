# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 22:02] - none
- Read the MLoRQ paper and extracted the main algorithm: Hessian-aware per-layer candidate generation, Pareto filtering, and memory-constrained mixed rank/precision selection.
- Implemented an initial runnable MLoRQ pipeline and quantization-only baseline for ImageNet transformer compression.
- Prepared a GPU smoke job to verify the real method executes end-to-end before claiming `method_runs`.

## Stop Justification
- Not stopped.
