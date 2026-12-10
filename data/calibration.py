"""Calibration data for post-training compression.

Methods may only use *unlabeled* ImageNet-train images from the fixed pool in
``data/calib_pool_train.json`` (5005 images; fetched by scripts/download.sh).
No ImageNet-validation image and no label is ever needed by a method.

This module does not depend on ``method/`` and is shared by the reference
method, the baselines and any future method.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
POOL_MANIFEST = ROOT / "data" / "calib_pool_train.json"
TRAIN_ROOT = ROOT / "data" / "downloads" / "imagenet" / "train"


def pool_paths() -> list[str]:
    """Relative paths (``<synset>/<file>.JPEG``) of every image in the pool."""
    rows = json.loads(POOL_MANIFEST.read_text())["samples"]
    return [row["path"] for row in rows]


def select_paths(count: int, seed: int) -> list[str]:
    """A seeded random subset of the pool (``count`` <= 5005)."""
    paths = pool_paths()
    if count > len(paths):
        raise ValueError(f"calibration pool has {len(paths)} images, {count} requested")
    order = list(range(len(paths)))
    random.Random(seed).shuffle(order)
    return [paths[i] for i in order[:count]]


def eval_transform(model_name: str):
    """The model's standard evaluation preprocessing (same as the evaluators)."""
    import timm

    model = timm.create_model(model_name, pretrained=False)
    cfg = timm.data.resolve_model_data_config(model)
    return timm.data.create_transform(**cfg, is_training=False)


def load_images(paths: list[str], model_name: str) -> torch.Tensor:
    """Decode and preprocess pool images into a float tensor (N, 3, H, W)."""
    transform = eval_transform(model_name)
    tensors = []
    for rel in paths:
        with Image.open(TRAIN_ROOT / rel) as img:
            tensors.append(transform(img.convert("RGB")))
    return torch.stack(tensors)
