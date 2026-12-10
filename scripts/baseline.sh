#!/bin/bash
# Run the paper's ablation baselines (same pipeline, components removed) and
# score them on the visible slice.
#
#   mlorq_no_lorada        MLoRQ without the LoRAda fine-tuning stage
#   mp_only                quantization-only mixed precision (no low-rank candidates)
#   hessian_aware_mp       HAWQ-v2 style Tr(H)-weighted allocation
#   near_uniform_adaround  ~3-bit near-uniform allocation + AdaRound
#   near_uniform_rtn       ~3-bit near-uniform allocation, round-to-nearest
#
# Usage: bash scripts/baseline.sh [comma-separated variants] [extra run_mlorq args]
set -euo pipefail
cd /home/user
VARIANTS="${1:-mlorq_no_lorada,mp_only,hessian_aware_mp,near_uniform_adaround,near_uniform_rtn}"
shift || true
python -m method.run_mlorq --out-root checkpoints --variants "$VARIANTS" "$@"
bash scripts/evaluate.sh
