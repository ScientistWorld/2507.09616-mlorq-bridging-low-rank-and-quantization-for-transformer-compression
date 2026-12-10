#!/bin/bash
# Job entry point. This revision runs the hardening study (scripts/hardening/study.sh),
# which also regenerates the reference artifacts in checkpoints/ and the
# graded scores (scoring/scores_train.json, scoring/scores_test.json).
set -uo pipefail
cd /home/user
echo "[run] started_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
test -f data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors
test -d data/downloads/imagenet/train && test -d data/downloads/imagenet/val
bash scripts/hardening/study.sh
echo "[run] completed_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
