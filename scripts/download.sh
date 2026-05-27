#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~110 MB for model weights, plus ImageNet if
# the user supplies/fetches the public validation archive separately.
# Estimated disk usage after extraction: ~110 MB plus ImageNet.
#
# This script writes only to workspace-local paths so it remains portable on a
# fresh clone.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/deit_tiny_patch16_224.fb_in1k
mkdir -p data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k

[ -e data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors ] || \
  curl -L https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/model.safetensors \
    -o data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors

[ -e data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors ] || \
  curl -L https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k/resolve/main/model.safetensors \
    -o data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors

cat > data/downloads/README_imagenet.txt <<'TXT'
This reproduction expects ImageNet in ImageFolder layout at:
  data/downloads/imagenet/{train,val}/<wnid>/*.JPEG

ImageNet redistribution is license-gated, so this script cannot fetch the
archive without user credentials. Place or symlink an authorized ImageNet copy
at data/downloads/imagenet before running jobs.
TXT
