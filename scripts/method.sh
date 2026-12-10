#!/bin/bash
# Run the paper's method (MLoRQ) and write its artifacts to
# checkpoints/mlorq_vit_s/<experiment>/, then score them on the visible slice.
#
# Usage: bash scripts/method.sh [extra run_mlorq args, e.g. --seed 1 --suffix _s1]
set -euo pipefail
cd /home/user
python -m method.run_mlorq --out-root checkpoints --variants mlorq "$@"
bash scripts/evaluate.sh
