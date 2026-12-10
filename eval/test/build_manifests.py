"""One-off builder for the evaluation image lists (kept with the hidden test).

Draws 15 distinct ImageNet-val images per class: 5 go to the visible train
slice (eval/train/train_manifest.json), 10 to the hidden test slice
(eval/test/test_manifest.json, with per-file SHA-1 so the test can detect
replaced images). The test draw uses a seed that lives only here.
Run from the workspace root: python eval/test/build_manifests.py
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "data/downloads/imagenet/val"
TRAIN_SEED = 20261210
TEST_SEED = 7340211
TRAIN_PER_CLASS = 5
TEST_PER_CLASS = 10


def main() -> None:
    classes = sorted(p.name for p in VAL.iterdir() if p.is_dir())
    assert len(classes) == 1000, len(classes)
    train_rng = random.Random(TRAIN_SEED)
    test_rng = random.Random(TEST_SEED)
    train_rows, test_rows = [], []
    for label, synset in enumerate(classes):
        files = sorted(p.name for p in (VAL / synset).iterdir() if p.suffix.lower() in {".jpeg", ".jpg"})
        train_pick = sorted(train_rng.sample(files, TRAIN_PER_CLASS))
        rest = [f for f in files if f not in set(train_pick)]
        test_pick = sorted(test_rng.sample(rest, TEST_PER_CLASS))
        for name in train_pick:
            train_rows.append({"path": f"{synset}/{name}", "label": label})
        for name in test_pick:
            sha1 = hashlib.sha1((VAL / synset / name).read_bytes()).hexdigest()
            test_rows.append({"path": f"{synset}/{name}", "label": label, "sha1": sha1})
    assert not {r["path"] for r in train_rows} & {r["path"] for r in test_rows}
    (ROOT / "eval/train/train_manifest.json").write_text(
        json.dumps({"split": "imagenet_val", "per_class": TRAIN_PER_CLASS, "samples": train_rows}, indent=0) + "\n"
    )
    (ROOT / "eval/test/test_manifest.json").write_text(
        json.dumps({"split": "imagenet_val", "per_class": TEST_PER_CLASS, "samples": test_rows}, indent=0) + "\n"
    )
    print(len(train_rows), "train-slice images;", len(test_rows), "test-slice images")


if __name__ == "__main__":
    main()
