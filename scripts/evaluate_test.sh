#!/bin/bash
# Hidden test: scores every method directory under checkpoints/ on the held-out
# ImageNet-val slice and writes scoring/scores_test.json from scratch.
# Takes no arguments and reads no environment variables. If the evaluator
# crashes, every method gets the worst value in every metric.
set -uo pipefail
cd /home/user
rm -f scoring/scores_test.json
python eval/test/evaluate.py
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s scoring/scores_test.json ]; then
  echo "[evaluate_test] evaluator failed (rc=$rc); writing worst values for every method" >&2
  python eval/test/fallback_worst.py checkpoints scoring/scores_test.json
fi
exit 0
