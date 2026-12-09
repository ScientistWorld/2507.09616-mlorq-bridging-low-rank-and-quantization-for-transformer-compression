"""Calibration manifests for the reproduced method (no torch needed).

val_seed    the reference's own calibration recipe (data/imagenet_subset.py:
            1 validation image per class, class-sorted) with a different seed.
            The method reads only the first calib_batches*batch_size rows.
train_tree  1 ImageNet *train* image per class in shuffled class order, exposed
            as <root>/val/<class>/<file> symlinks because method/run_mlorq.py
            always reads the "val" split of --data-root.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.imagenet_subset import build_subset_manifest  # noqa: E402

IMAGENET = Path("/home/user/data/downloads/imagenet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val_seed", "train_tree"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()

    if args.mode == "val_seed":
        build_subset_manifest(IMAGENET, "val", args.out, samples_per_class=1, seed=args.seed)
    else:
        rng = random.Random(args.seed)
        classes = sorted(p.name for p in (IMAGENET / "val").iterdir() if p.is_dir())
        rows = []
        for label, cls in enumerate(classes):
            name = rng.choice(sorted(os.listdir(IMAGENET / "train" / cls)))
            link = args.root / "val" / cls / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(IMAGENET / "train" / cls / name)
            rows.append({"path": f"{cls}/{name}", "label": label})
        rng.shuffle(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"split": "train", "samples": rows}, indent=2) + "\n")
    print(f"[make_calib] {args.mode} seed={args.seed} -> {args.out}")


if __name__ == "__main__":
    main()
