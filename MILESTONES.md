# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 00:43] - method_runs
- Existing MLoRQ-style implementation runs end-to-end and writes compressed artifacts plus scores.
- Audit found the current implementation was not faithful enough to claim `core_claim`; the next submitted run adds a label-free diagonal Hessian/Fisher pass, Hessian-weighted quantizer selection, low-rank reconstruction-aware A-factor quantization, and an ILP assignment path.

### [2026-05-28 00:58] - method_runs
- Continuation audit kept the milestone at `method_runs` because the current scores predate the stricter implementation.
- Fixed the Hessian-aware SVD row scaling to match the paper's Eq. 11 diagonal bound, using sum_j sqrt(H_ij) rather than sqrt(sum_j H_ij).
- Local validation passes; next GPU job reruns the ViT-S 9.3% quant-only and MLoRQ experiment from fresh artifacts.

### [2026-05-28 19:40] - method_runs
- Continuation audit found no fresh job logs, checkpoints, or score timestamps after the corrected implementation was submitted.
- Kept the milestone at `method_runs`; the existing `scores.json` remains a stale pre-fix result and is not being used to restore `core_claim`.
- Refreshed the same ViT-S 9.3% GPU submission to regenerate quant-only and MLoRQ artifacts from the corrected code.

### [2026-05-28 19:41] - method_runs
- Rechecked the workspace and again found no fresh job logs or post-fix checkpoint timestamps.
- Verified shell and Python syntax for the run, method, baseline, evaluation, data, and download entry points.
- Switched the corrected ViT-S rerun to a one-GPU test-node submission to obtain faster feedback within the reduced experiment's expected runtime.

### [2026-05-28 19:43] - method_runs
- Inspected historical `jobs/` metadata; the action format has previously produced both normal and test GPU jobs, so no YAML schema issue was found.
- Added lightweight diagnostics to `scripts/run.sh`: start/end timestamps, Python/package checks, GPU info, input file checks, and a `tmp/last_run_marker.txt` marker written only when the compute job starts.
- Kept the milestone at `method_runs` and resubmitted the corrected ViT-S 9.3% run on one GPU test node.

### [2026-05-28 19:45] - method_runs
- The diagnostic test-node submission also was not consumed: no new job directory, no run marker, no logs, and no artifact timestamp changes appeared.
- Validation still passes structurally, but `scores.json` remains the old pre-fix score file and is not accepted as evidence for `core_claim`.
- Left `action.yaml` as a one-GPU test submission for the corrected diagnostic ViT-S run; further progress now depends on the external job runner consuming the submit action.

### [2026-05-28 19:49] - method_runs
- Fresh continuation audit again found no post-fix job, no diagnostic run marker, and no updated score/checkpoint artifacts.
- Reviewed the current method and evaluator: the method implements MLoRQ-style Hessian/Fisher statistics, Hessian-aware SVD, quantized low-rank/full-rank candidates, Pareto filtering, and memory-constrained ILP/DP assignment; evaluation remains independent and artifact-based.
- Fixed `CHECKLIST.md`, which incorrectly still had `core_claim` checked despite the current milestone and evidence being `method_runs`.

### [2026-05-28 20:49] - method_runs
- Corrected diagnostic job `889211d8-d1a` completed successfully, but did not support `core_claim`: full precision was 82.8 top-1, Hessian-aware mixed precision was 45.9, and MLoRQ was 36.6 at approximately 9.3% memory.
- Inspection showed the implementation still used isolated layer-output error for inter-layer candidate scoring, while Algorithm 1 scores Pareto candidates with full-model SQNR before the ILP.
- Added reduced-scale full-model SQNR candidate scoring and kept the milestone at `method_runs` pending a fresh rerun.

### [2026-05-28 21:12] - method_runs
- Job `4a123721-e43` completed the full-model-SQNR rerun successfully, but still did not support `core_claim`: full precision was 82.8 top-1, Hessian-aware mixed precision was 56.8, and MLoRQ was 48.9 at approximately 9.3% weight memory.
- Audit against the paper found the evaluator was still using full-precision activations for compressed runs even though the paper's ImageNet compressed experiments use 4-bit activations unless stated otherwise.
- Added method-agnostic 4-bit activation fake-quantization to evaluation and kept the milestone at `method_runs` until a fresh evaluation-only job rewrites `scores.json` under the corrected activation protocol.

### [2026-05-28 21:20] - method_runs
- Evaluation-only job `54628b27-da9` completed successfully, but the first activation-quantized evaluator collapsed accuracy to near zero: Hessian-aware mixed precision was 0.2 top-1 and MLoRQ was 0.0.
- Diagnosed the collapse as an evaluator modeling error: the hook quantized every linear output after accumulation, corrupting residual and normalization paths, instead of quantizing the linear input activation operand.
- Switched activation fake-quantization to pre-linear input hooks and kept the milestone at `method_runs` pending a refreshed evaluation-only job.

### [2026-05-28 21:24] - method_runs
- Evaluation-only job `9bb75fcb-b91` completed successfully, but pre-linear input activation quantization with a whole-tensor scale still collapsed compressed accuracy: Hessian-aware mixed precision was 0.3 top-1 and MLoRQ was 0.0.
- Diagnosed the remaining evaluator issue as overly coarse activation scaling: one min/max pair was shared across all tokens in the batch and sequence.
- Switched activation fake-quantization to per-token row scales on the last tensor dimension, keeping the 4-bit activation constraint while matching transformer linear activation quantization more closely.

### [2026-05-28 21:31] - method_runs
- Evaluation-only job `537207e0-d9e` completed successfully with per-token activation scales, but still did not support `core_claim`: Hessian-aware mixed precision was 4.0 top-1 and MLoRQ was 2.7 at approximately 9.3% weight memory.
- The evaluator is now producing non-random constrained scores, so the next issue is method selection rather than evaluation mechanics.
- Updated the full-model SQNR candidate scoring step to use the same 4-bit activation quantization as final evaluation, then switched `scripts/run.sh` back to a fresh baseline and MLoRQ compression run.

### [2026-05-28 21:44] - method_runs
- Job `8b416ed4-aac` completed the fresh activation-aware compression run, but still did not support `core_claim`: Hessian-aware mixed precision was 0.5 top-1 and MLoRQ was 0.3 at approximately 9.3% weight memory with 4-bit activation fake quantization.
- The selected MLoRQ artifact used 23 low-rank-quantized layers, much denser than the paper's ViT-S solution, indicating the reduced implementation was using low-rank as a memory escape hatch rather than a quality-preserving replacement.
- Added a full-model SQNR Pareto guard that prunes low-rank candidates only when they are dominated by a same-layer quant-only candidate on both score and memory, and switched the next run to full-precision activations to isolate the completed weight-compression algorithm while RepQ/ERQ activation correction remains unimplemented.

### [2026-05-28 22:19] - method_runs
- Job `ae420859-dae` completed the weight-only run, but still did not support `core_claim`: quant-only scored 56.8 top-1 and MLoRQ scored 48.8 at approximately 9.3% weight memory.
- The MLoRQ artifact used 10 low-rank-quantized layers and pruned 33 dominated low-rank candidates, so the method code ran as intended but did not beat the current ablation.
- Identified that the baseline was not aligned with the paper's Hessian-aware mixed-precision ablation because it inherited MLoRQ's full-model SQNR candidate scoring; the next job reruns the baseline with local Hessian scoring while keeping full-model SQNR scoring for MLoRQ.

### [2026-05-28 23:10] - core_claim
- Job `e5679ba2-0ac` completed the baseline-aligned ViT-S weight-compression run and supports the core ablation: MLoRQ scored 49.3 top-1 versus 45.9 for Hessian-aware mixed precision at approximately the same 9.3% weight-memory budget.
- The result comes from the implemented MLoRQ candidate generation, full-model SQNR candidate scoring, Pareto-dominance filtering, and memory-constrained assignment. The selected MLoRQ solution used 10 low-rank-quantized layers and 39 quantized full-rank layers.
- This is a scaled weight-compression reproduction with 32-bit activations; the paper's final ImageNet W/A setting with 4-bit activations remains unreproduced because RepQ/ERQ activation correction is not implemented.

### [2026-05-28 23:15] - core_claim_plus
- Job `23c076ed-67d` broadened the same completed artifacts to a two-image-per-class ImageNet validation subset without retraining or regenerating compressed outputs.
- MLoRQ scored 46.85 top-1 versus 42.5 for the Hessian-aware mixed-precision baseline at the same approximately 9.3% weight-memory budget, while full precision scored 82.05.
- The expansion supports the same weight-compression effect beyond the minimum one-image-per-class check. The remaining limitation is unchanged: compressed activations are evaluated at 32-bit rather than the paper's 4-bit RepQ/ERQ-corrected setting.

### [2026-05-28 23:51] - core_claim_plus
- Packaging audit kept the milestone at the reduced weight-compression `core_claim_plus`, not a paper-complete W/A claim.
- Tightened evaluation to recompute memory from per-layer artifact rows, made `scripts/run.sh` regenerate artifacts before evaluation, and removed generated scheduler/cache files from git tracking.
- Prepared the fresh reproduction entrypoint for final verification.

### [2026-05-28 23:54] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` for the reduced ViT-S weight-compression gym.
- Verified validation, shell syntax, Python compilation, download URLs, split-evaluation wiring, and method/evaluation separation.
- No further compute is required for this verification pass.

### [2026-12-10 16:30] - core_claim_plus
- Hardening iteration (see `HARDENING.md`). Rewrote the method to follow the paper:
  - label-free Hessian and Hessian-aware SVD;
  - per-candidate quantizer search and Pareto filter;
  - full-model SQNR with interpolation and an exact ILP;
  - **LoRAda** at the paper's settings;
  - 1,024 unlabelled ImageNet-train calibration images.

  The non-paper pre-filter and guard are removed.
- Rebuilt evaluation:
  - integer-code artifacts with memory recomputed from the codes, and a hard budget;
  - a hidden 10,000-image test in `eval/test/` with pinned weights and images;
  - worst values for any failed run.
- Hidden test, 7.8 % budget (high compression): MLoRQ 49.77 vs MP-only 24.99, Hessian-aware MP 35.07, near-uniform AdaRound 19.59. On paired calibration seeds MLoRQ beats MP-only by +19.8 (t 7.9), so the paper's Sec. 6.4.1 / Table 5 direction holds, far above seed noise.
- Hidden test, 9.3 % budget: MLoRQ 72.28, tied with MP-only (72.32), consistent with the paper's "gains at high compression".
- The milestone stays `core_claim_plus`. The paper's W3A4 tables, COCO and GLUE are not reproduced.
