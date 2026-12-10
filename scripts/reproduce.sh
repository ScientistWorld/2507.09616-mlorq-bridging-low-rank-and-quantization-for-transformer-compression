#!/bin/bash
# Gold-standard reproduction: build every reference artifact (MLoRQ and its
# ablation baselines, seed 0, both memory budgets) into checkpoints/, then
# score them on the visible slice and on the hidden test.
#
# Assumes data/models were fetched with scripts/download.sh. One GPU,
# roughly 3-4 h (most of it LoRAda / AdaRound at 20k iterations per layer).
set -euo pipefail
cd /home/user
python -m method.run_mlorq --out-root checkpoints --seed 0
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
