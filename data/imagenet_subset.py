from __future__ import annotations

import json
import random
from pathlib import Path


def build_subset_manifest(data_root: str | Path, split: str, output: str | Path, samples_per_class: int = 2, seed: int = 0) -> None:
    """Write a small deterministic ImageNet ImageFolder manifest.

    The manifest stores paths relative to the split directory and class indices
    following torchvision ImageFolder's alphabetical class ordering.
    """
    split_dir = Path(data_root) / split
    classes = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])
    rng = random.Random(seed)
    rows: list[dict[str, int | str]] = []
    for class_idx, class_name in enumerate(classes):
        files = sorted(
            [
                p
                for p in (split_dir / class_name).iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            ]
        )
        if not files:
            continue
        chosen = files if len(files) <= samples_per_class else rng.sample(files, samples_per_class)
        for path in sorted(chosen):
            rows.append({"path": str(path.relative_to(split_dir)), "label": class_idx})
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"split": split, "samples": rows}, indent=2) + "\n")

