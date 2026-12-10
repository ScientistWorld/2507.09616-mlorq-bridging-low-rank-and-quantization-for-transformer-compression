# Train/Test Evaluation Design Notes

> **Superseded (2026-12-10).** This file describes an earlier evaluator: self-reported `compression_summary.json`, the `imagenet_component_ablation` experiment, and an activation-bits knob. The current artifact contract and evaluation are in `briefing/evaluation.md`; the hardening changes and their verification are in `HARDENING.md`.

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They call separate modules, write `scoring/scores_train.json` and `scoring/scores_test.json`, and use train/test-specific temporary method-index paths.
- Checked `eval/train/` and `eval/test/` for cross-imports. The train slice does not import or reference the test evaluator, and the test slice does not import the train evaluator.
- Checked that evaluation scores are computed from submitted artifacts: compressed methods must provide `compression_summary.json` and `compressed_state.pt`; full precision uses the configured base weights.
- Checked `scoring/reference.json` for paper-agreement metric names. No active metric is a deviation-from-paper or fit-to-published-number metric.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both evaluate scripts. `jq` is not installed on this node, so JSON validation was limited to direct source inspection.

## Changed

- Added metric triangulation to both train and test evaluators:
  - `top5_accuracy` rewards preserving broader ImageNet class ranking and reduces overfitting to a single top-1 threshold.
  - `cross_entropy` penalizes confidently wrong predictions that could hide behind similar top-1 accuracy.
- Kept the same method-discovery and artifact-loading interface for train and test, so future methods are still evaluated through their produced checkpoints rather than through this reproduction's internals.
- Added the new metrics to `scoring/reference.json` for the existing experiments only.
- Added the required `description` field to every metric definition in `scoring/reference.json`.

## Runtime Concerns For Runner Iteration

- The default manifest has two images per class and the split is one image per class per slice. That is intentionally balanced, but still small; top-1 can be noisy. The added top-5 and cross-entropy metrics should help, but the runner should watch for metric saturation or high variance.
- The test evaluator can restrict methods to names present in train scores when `scoring/scores_train.json` exists. If a final test run is executed without a preceding train run, it falls back to method discovery.
- `reference.json` now lists `top5_accuracy` and `cross_entropy`, while historical paper-reported result entries only contain the originally reported quantities. This is deliberate: the new metrics are for future scored artifacts, not paper-number agreement.

## Runner Iteration Results

- Ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` through `scripts/run.sh` on the existing final artifacts.
- Final split score files use the reference experiment key `imagenet_component_ablation` and contain the referenced methods `full_precision_vit_s`, `hessian_aware_mp_vit_s`, and `mlorq_vit_s`.
- The MLORQ reproduction is ahead of the compressed baseline on top-1 in both slices: 47.3 vs 41.2 on train, and 46.4 vs 43.8 on test.
- Train/test gaps are small enough for this two-image-per-class slice: MLORQ top-1 changes by -0.9 points and cross-entropy is effectively unchanged.
- `python validate.py` passes after restricting the final submitted run to named reference methods, avoiding an unreferenced extra checkpoint directory.
