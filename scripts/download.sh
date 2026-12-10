#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Every fetch is skipped when its outputs already
# exist, and the script works from an empty data/downloads/.
#
#   data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors
#       pretrained ViT-S (timm, Hugging Face), ~88 MB, pinned by SHA-256 in eval/
#   data/downloads/imagenet/val/<synset>/ILSVRC2012_val_*.JPEG
#       ImageNet-1k validation (50k images, ~6.4 GB) from the public webdataset
#       mirror huggingface.co/datasets/dark-xet/imagenet-1k-wds, shards 00..63.
#       The mirror stores the original JPEG bytes and the original
#       <synset>/<filename>; the evaluators verify the pinned SHA-1 of every
#       test image.
#   data/downloads/imagenet/train/<synset>/<file>.JPEG
#       the unlabeled calibration pool (data/calib_pool_train.json, 5,005
#       ImageNet-train images) = the contents of train shards 0000..0003 of the
#       same mirror (~0.6 GB).
#
# Estimated download: ~7.1 GB; disk after extraction: ~7.1 GB (tar shards are
# deleted after extraction).

set -euo pipefail
cd /home/user

MIRROR="https://huggingface.co/datasets/dark-xet/imagenet-1k-wds/resolve/main"
WEIGHTS_DIR=data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k
SHARD_DIR=data/downloads/imagenet_wds
mkdir -p "$WEIGHTS_DIR" "$SHARD_DIR" data/downloads/imagenet/val data/downloads/imagenet/train

# ---- pretrained weights
[ -s "$WEIGHTS_DIR/model.safetensors" ] || \
  curl -fL --retry 5 "https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k/resolve/main/model.safetensors" \
    -o "$WEIGHTS_DIR/model.safetensors"

# ---- helper: are all files of a manifest present?
missing() {  # $1 = manifest json, $2 = image root
  python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())["samples"]
root = Path(sys.argv[2])
print(sum(not (root / r["path"]).is_file() for r in rows))
PY
}

# ---- helper: extract one webdataset shard into <root>/<synset>/<filename>
extract_shard() {  # $1 = tar, $2 = out root
  python3 - "$1" "$2" <<'PY'
import json, shutil, sys, tarfile
from pathlib import Path
shard, out_root = Path(sys.argv[1]), Path(sys.argv[2])
with tarfile.open(shard) as tf:
    members = {m.name: m for m in tf.getmembers() if m.isfile()}
    for name, member in members.items():
        if not name.endswith(".json"):
            continue
        meta = json.loads(tf.extractfile(member).read().decode("utf-8"))
        rel = Path(meta["filename"])
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 2:
            raise RuntimeError(f"unexpected filename {rel} in {shard}")
        stem = name[: -len(".json")]
        image = next((members[stem + ext] for ext in (".jpg", ".jpeg", ".JPEG", ".png") if stem + ext in members), None)
        if image is None:
            continue
        dest = out_root / rel
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tf.extractfile(image) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.rename(dest)
PY
}

fetch_split() {  # $1 = shard prefix, $2 = id list, $3 = out root
  local prefix=$1 ids=$2 out=$3
  for id in $ids; do
    local shard="$SHARD_DIR/${prefix}-${id}.tar"
    [ -s "$shard" ] || curl -fL --retry 5 "$MIRROR/${prefix}-${id}.tar" -o "$shard.part"
    [ -s "$shard" ] || mv "$shard.part" "$shard"
    extract_shard "$shard" "$out"
    rm -f "$shard"
  done
}

# ---- ImageNet validation (train-eval slice + hidden test slice)
need_val=$(( $(missing eval/train/train_manifest.json data/downloads/imagenet/val) + \
             $(missing eval/test/test_manifest.json data/downloads/imagenet/val) ))
if [ "$need_val" -gt 0 ]; then
  echo "[download] $need_val validation images missing; fetching validation shards"
  fetch_split imagenet1k-validation "$(seq -w 0 63)" data/downloads/imagenet/val
fi

# ---- unlabeled calibration pool (ImageNet train)
need_train=$(missing data/calib_pool_train.json data/downloads/imagenet/train)
if [ "$need_train" -gt 0 ]; then
  echo "[download] $need_train calibration images missing; fetching train shards 0000-0003"
  fetch_split imagenet1k-train "0000 0001 0002 0003" data/downloads/imagenet/train
fi

left=$(( $(missing eval/train/train_manifest.json data/downloads/imagenet/val) + \
         $(missing eval/test/test_manifest.json data/downloads/imagenet/val) + \
         $(missing data/calib_pool_train.json data/downloads/imagenet/train) ))
[ "$left" -eq 0 ] || { echo "[download] $left images still missing" >&2; exit 1; }
echo "[download] done"
