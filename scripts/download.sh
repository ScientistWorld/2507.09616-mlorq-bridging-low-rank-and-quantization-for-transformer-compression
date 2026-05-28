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
# Estimated total download size: ~6.8 GB for ImageNet validation shards plus
# ~90 MB for model weights.
# Estimated disk usage after extraction: ~13.5 GB.
#
# This script writes only to workspace-local paths so it remains portable on a
# fresh clone.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k
mkdir -p data/downloads/imagenet_wds/validation
mkdir -p data/downloads/imagenet/val

[ -e data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors ] || \
  curl -fL --retry 3 https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k/resolve/main/model.safetensors \
    -o data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors

for shard_id in $(seq -w 0 63); do
  shard="data/downloads/imagenet_wds/validation/imagenet1k-validation-${shard_id}.tar"
  [ -e "$shard" ] || \
    curl -fL --retry 3 "https://huggingface.co/datasets/dark-xet/imagenet-1k-wds/resolve/main/imagenet1k-validation-${shard_id}.tar" \
      -o "$shard"
done

if [ ! -e data/downloads/imagenet/.validation_extracted ]; then
  python - <<'PY'
from pathlib import Path
import shutil
import tarfile

shard_dir = Path("data/downloads/imagenet_wds/validation")
out_root = Path("data/downloads/imagenet/val")
out_root.mkdir(parents=True, exist_ok=True)
for label in range(1000):
    (out_root / f"{label:04d}").mkdir(exist_ok=True)

count = 0
for shard in sorted(shard_dir.glob("imagenet1k-validation-*.tar")):
    with tarfile.open(shard) as tf:
        members = {member.name: member for member in tf.getmembers() if member.isfile()}
        images = {
            Path(name).with_suffix("").name: member
            for name, member in members.items()
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        }
        for name, cls_member in members.items():
            if Path(name).suffix.lower() != ".cls":
                continue
            stem = Path(name).with_suffix("").name
            image_member = images.get(stem)
            if image_member is None:
                continue
            cls_file = tf.extractfile(cls_member)
            image_file = tf.extractfile(image_member)
            if cls_file is None or image_file is None:
                continue
            label = int(cls_file.read().decode("utf-8").strip())
            suffix = Path(image_member.name).suffix.lower()
            out_path = out_root / f"{label:04d}" / f"{stem}{suffix}"
            if not out_path.exists():
                with out_path.open("wb") as fh:
                    shutil.copyfileobj(image_file, fh)
            count += 1

if count == 0:
    raise RuntimeError(f"no ImageNet validation samples extracted from {shard_dir}")
Path("data/downloads/imagenet/.validation_extracted").write_text(f"{count}\n")
PY
fi
