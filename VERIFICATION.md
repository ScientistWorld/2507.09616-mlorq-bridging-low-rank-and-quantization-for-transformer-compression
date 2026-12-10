# Verification Report

> **Superseded (2026-12-10).** This file describes an earlier evaluator: self-reported `compression_summary.json`, the `imagenet_component_ablation` experiment, and an activation-bits knob. The current artifact contract and evaluation are in `briefing/evaluation.md`; the hardening changes and their verification are in `HARDENING.md`.

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The milestone is justified for the reduced benchmark that was actually reproduced: ViT-S ImageNet weight compression at about 9.3% weight memory with 32-bit activations. The main score shows the proposed compressed artifact outperforming the Hessian-aware mixed-precision ablation, and the train/test split scores preserve the same ordering.

## Issues Found

- **Minor:** `scoring/EXPERIMENTS.md` documented the two-image-per-class expansion even though `scoring/scores.json` only scores `imagenet_component_ablation`. This could confuse from-scratch scientist agents about the actual gym baseline.
- **Minor:** `action.yaml` was still set to submit a packaging smoke job from the previous iteration. For final verification, the correct terminal action is `done`.
- **Cosmetic / external:** The live environment still reports local modifications in root `README.md` and `manifest.json`. These were pre-existing system/live-environment changes and were not part of the verification fixes.

## Fixes Applied

- Trimmed `scoring/EXPERIMENTS.md` so it describes only the experiment present in `scoring/scores.json`.
- Verified all `scripts/download.sh` URLs: the model URL and all 64 ImageNet validation shard URLs resolved to HTTP 200 with `curl -I -L --max-time 15`.
- Confirmed `eval/` and `data/` do not import from `method/`, no committed code references `shared/`, train/test evaluation method keys match, and evaluation reads compressed artifacts.
- Re-ran `python validate.py --compare`, `bash -n scripts/*.sh`, and `python -m compileall -q eval method data baseline`; all checks passed.
- Set `action.yaml` to `done` with milestone `core_claim_plus`.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced, reduced setting. Improve-mode agents can run the method, baseline, and evaluator; from-scratch agents can use the method-agnostic problem/evaluation/data interface without importing from `method/`. The main limitation is scientific scope rather than packaging: the paper-complete 4-bit activation correction and full ImageNet protocol were not reproduced.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced ViT-S weight-compression reproduction with 32-bit activations, not the paper-complete 4-bit activation setting.
