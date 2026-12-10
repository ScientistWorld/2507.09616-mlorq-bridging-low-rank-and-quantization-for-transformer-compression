#!/bin/bash
# Standard evaluation entry point: scores every method directory under
# checkpoints/ on the visible ImageNet-val slice (eval/train/) and writes
# scoring/scores.json. Uses only code in eval/. See briefing/evaluation.md for
# the artifact contract (checkpoints/<method>/<experiment>/compressed_linear.pt).
set -euo pipefail
cd /home/user
python eval/train/evaluate.py --out scoring/scores.json "$@"
