#!/bin/bash
# Job entry point: regenerate the gym's reference artifacts (MLoRQ + ablation
# baselines, calibration seed 0, both budgets) into checkpoints/ and score
# them on the visible slice and the hidden test. Finished artifacts are
# skipped, so a rerun only fills in what is missing.
#
# The hardening study that produced HARDENING.md is scripts/hardening/study.sh.
set -euo pipefail
cd /home/user
echo "[run] started_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
test -f data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors
test -d data/downloads/imagenet/train && test -d data/downloads/imagenet/val
bash scripts/reproduce.sh
bash scripts/evaluate.sh
echo "[run] completed_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
