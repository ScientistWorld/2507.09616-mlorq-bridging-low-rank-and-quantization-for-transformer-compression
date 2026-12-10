#!/bin/bash
# Visible evaluation slice (5,000 ImageNet-val images, disjoint from the hidden
# test). Scores every method directory under checkpoints/ and writes
# scoring/scores_train.json. Same artifact contract and budgets as the test.
set -euo pipefail
cd /home/user
python eval/train/evaluate.py "$@"
