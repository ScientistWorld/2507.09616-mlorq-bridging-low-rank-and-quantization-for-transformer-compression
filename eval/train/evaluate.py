#!/usr/bin/env python3
"""Visible evaluation slice: score compressed models on 5,000 ImageNet-val images.

Usage (from the workspace root):
    bash scripts/evaluate_train.sh                       # every method under checkpoints/
    python eval/train/evaluate.py --methods my_method    # a subset
    python eval/train/evaluate.py --checkpoints-root tmp/my_ckpts --out tmp/scores.json

Artifact contract (identical to the hidden test): for each experiment the file
``<checkpoints>/<method>/<experiment>/compressed_linear.pt`` holds integer codes
and per-row scales for every nn.Linear of the pretrained ViT-S (see
briefing/evaluation.md). Weight memory is recomputed from the codes; an
artifact over its budget, missing, or malformed scores the worst value.
Every non-Linear tensor comes from the pretrained weights. Activations stay
full precision. The slice is 5 images per class (eval/train/train_manifest.json),
disjoint from the hidden test images.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"
BASE_WEIGHTS = ROOT / "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
IMAGE_ROOT = ROOT / "data/downloads/imagenet/val"
MANIFEST = HERE / "train_manifest.json"
ARTIFACT = "compressed_linear.pt"
EXPERIMENTS = {"imagenet_vits_9p3pct": 9.3, "imagenet_vits_7p8pct": 7.8125}
WORST = {"top1_accuracy": 0.0, "top5_accuracy": 0.0, "weights_memory_pct": 100.0}
INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


class InvalidArtifact(Exception):
    pass


def method_key(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower() or "method"


def pretrained_model():
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(load_file(str(BASE_WEIGHTS), device="cpu"), strict=True)
    return model.eval()


def slice_images(model):
    import timm
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    cfg = timm.data.resolve_model_data_config(model)
    size = int(cfg["input_size"][-1])
    resize = math.floor(size / float(cfg["crop_pct"]))
    mode = InterpolationMode.BICUBIC if cfg["interpolation"] == "bicubic" else InterpolationMode.BILINEAR
    pre = transforms.Compose([transforms.Resize(resize, interpolation=mode), transforms.CenterCrop(size)])
    rows = json.loads(MANIFEST.read_text())["samples"]
    pixels = torch.empty((len(rows), size, size, 3), dtype=torch.uint8)
    targets = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
    for i, row in enumerate(rows):
        with Image.open(IMAGE_ROOT / row["path"]) as img:
            pixels[i] = torch.from_numpy(np.asarray(pre(img.convert("RGB")), dtype=np.uint8).copy())
    return pixels, targets, cfg["mean"], cfg["std"]


@torch.no_grad()
def accuracy(model, pixels, targets, mean, std, device, batch: int = 250) -> dict[str, float]:
    model = model.to(device).eval()
    mu = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    sd = torch.tensor(std, device=device).view(1, 3, 1, 1)
    hit1 = hit5 = 0
    for i in range(0, pixels.shape[0], batch):
        x = (pixels[i : i + batch].to(device).permute(0, 3, 1, 2).float() / 255.0 - mu) / sd
        y = targets[i : i + batch].to(device)
        logits = model(x).float()
        if not torch.isfinite(logits).all():
            raise InvalidArtifact("non-finite logits")
        top = logits.topk(5, dim=1).indices
        hit1 += int((top[:, 0] == y).sum())
        hit5 += int((top == y[:, None]).any(dim=1).sum())
    return {"top1_accuracy": 100.0 * hit1 / pixels.shape[0], "top5_accuracy": 100.0 * hit5 / pixels.shape[0]}


def check_bits(entry, key):
    v = entry.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 16:
        raise InvalidArtifact(f"{key} must be an int in [1, 16]")
    return v


def check_codes(entry, key, shape, bits):
    t = entry.get(key)
    if not torch.is_tensor(t) or t.dtype not in INT_DTYPES or tuple(t.shape) != shape:
        raise InvalidArtifact(f"{key}: integer tensor of shape {shape} required")
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    if int(t.min()) < lo or int(t.max()) > hi:
        raise InvalidArtifact(f"{key}: codes outside the signed {bits}-bit range")
    return t.float()


def check_vec(entry, key, n, optional=False):
    t = entry.get(key)
    if t is None and optional:
        return None
    if not torch.is_tensor(t) or not t.is_floating_point() or tuple(t.shape) != (n,) or not torch.isfinite(t).all():
        raise InvalidArtifact(f"{key}: finite float tensor of shape ({n},) required")
    return t.float()


def dense(codes, scale, zero):
    return scale[:, None] * (codes if zero is None else codes - zero[:, None])


def build(path: Path, base, budget_pct: float):
    if not path.is_file():
        raise InvalidArtifact(f"missing {path}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise InvalidArtifact(f"cannot load: {exc}") from exc
    layers = {n: m for n, m in base.named_modules() if isinstance(m, nn.Linear)}
    entries = obj.get("layers") if isinstance(obj, dict) else None
    if not isinstance(entries, dict) or set(entries) != set(layers):
        raise InvalidArtifact("artifact must hold exactly one entry per nn.Linear")
    memory, full = 0, 0
    for name, mod in layers.items():
        e, (dy, dx) = entries[name], mod.weight.shape
        full += 32 * dy * dx
        if not isinstance(e, dict):
            raise InvalidArtifact(f"{name}: entry must be a dict")
        if e.get("kind") == "quant":
            memory += dy * dx * check_bits(e, "bits")
        elif e.get("kind") == "low_rank" and torch.is_tensor(e.get("codes_a")) and e["codes_a"].dim() == 2:
            memory += int(e["codes_a"].shape[1]) * (dy * check_bits(e, "bits_a") + dx * check_bits(e, "bits_b"))
        else:
            raise InvalidArtifact(f"{name}: kind must be 'quant' or 'low_rank'")
    pct = 100.0 * memory / full
    if not pct <= budget_pct + 1.0e-9:
        raise InvalidArtifact(f"memory {pct:.4f}% over the {budget_pct}% budget")
    model = copy.deepcopy(base)
    for name, mod in dict(model.named_modules()).items():
        if name not in layers:
            continue
        e, (dy, dx) = entries[name], mod.weight.shape
        if e["kind"] == "quant":
            b = e["bits"]
            w = dense(check_codes(e, "codes", (dy, dx), b), check_vec(e, "scale", dy), check_vec(e, "zero", dy, True))
        else:
            r = int(e["codes_a"].shape[1])
            if r < 1:
                raise InvalidArtifact(f"{name}: rank must be >= 1")
            a = dense(check_codes(e, "codes_a", (dy, r), e["bits_a"]), check_vec(e, "scale_a", dy), check_vec(e, "zero_a", dy, True))
            bm = dense(check_codes(e, "codes_b", (r, dx), e["bits_b"]), check_vec(e, "scale_b", r), check_vec(e, "zero_b", r, True))
            w = a @ bm
        if not torch.isfinite(w).all():
            raise InvalidArtifact(f"{name}: non-finite weight")
        mod.weight.data.copy_(w)
    return model, pct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints-root", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--out", type=Path, default=ROOT / "scoring" / "scores_train.json")
    ap.add_argument("--methods", default="", help="comma-separated method directory names (default: all)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wanted = {m for m in args.methods.split(",") if m}
    dirs = sorted(p for p in args.checkpoints_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) \
        if args.checkpoints_root.is_dir() else []
    dirs = [d for d in dirs if not wanted or d.name in wanted]
    if not dirs:
        sys.exit(f"no method directories under {args.checkpoints_root}")
    base = pretrained_model()
    pixels, targets, mean, std = slice_images(base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_top1 = accuracy(copy.deepcopy(base), pixels, targets, mean, std, device)["top1_accuracy"]
    payload = {"experiments": {}}
    for exp, budget in EXPERIMENTS.items():
        results, failures = {}, {}
        for d in dirs:
            key = method_key(d.name)
            try:
                model, pct = build(d / exp / ARTIFACT, base, budget)
                results[key] = {**accuracy(model, pixels, targets, mean, std, device), "weights_memory_pct": pct}
            except InvalidArtifact as exc:
                results[key] = dict(WORST)
                failures[key] = str(exc)
            print(f"[train-slice] {exp} {key}: {results[key]}" + (f" ({failures[key]})" if key in failures else ""), flush=True)
        payload["experiments"][exp] = {"results": results, "_info": {
            "budget_pct": budget, "images": int(pixels.shape[0]), "full_precision_top1": fp_top1,
            "activation_bits": 32, "failures": failures}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
