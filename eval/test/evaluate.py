#!/usr/bin/env python3
"""Hidden test: score every compressed model on disk.

Run as ``bash scripts/evaluate_test.sh`` (no arguments). Self-contained: it
imports nothing from the workspace, so method / data code cannot change it.

For every directory ``checkpoints/<method>/`` and every experiment below, the
artifact ``checkpoints/<method>/<experiment>/compressed_linear.pt`` is
validated, its weight memory is recomputed from the integer codes (paper
Eq. 15), and the model is rebuilt from the codes with every other tensor
(biases, LayerNorms, embeddings, patch embedding) taken from the pinned
pretrained weights. Top-1 / top-5 are measured on 10,000 ImageNet-val images
(10 per class) listed only in this folder, at full-precision activations.

A missing or invalid artifact, an artifact over the experiment's memory
budget, or any error scores the worst value in every metric. The output file
is deleted first and always rewritten from scratch.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"
BASE_WEIGHTS = ROOT / "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
BASE_SHA256 = "79c03c635cdfd798a364a9d8c4e5c0b7255b975ea2c9616046d4f77ab01435aa"
IMAGE_ROOT = ROOT / "data/downloads/imagenet/val"
MANIFEST = HERE / "test_manifest.json"
ARTIFACT = "compressed_linear.pt"
# experiment -> weight-memory budget, % of the 32-bit nn.Linear weight memory
EXPERIMENTS = {"imagenet_vits_9p3pct": 9.3, "imagenet_vits_7p8pct": 7.8125}
WORST = {"top1_accuracy": 0.0, "top5_accuracy": 0.0, "weights_memory_pct": 100.0}
INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
NO_METHOD_ROW = "no_method_artifacts"


class ArtifactError(Exception):
    pass


def clean_name(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower() or "method"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- model / data


def base_model(weights: Path):
    import timm
    from safetensors.torch import load_file

    if sha256_file(weights) != BASE_SHA256:
        raise RuntimeError(f"pretrained weights {weights} do not match the pinned SHA-256")
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    return model.eval()


def load_test_images(image_root: Path, model) -> tuple[torch.Tensor, torch.Tensor, tuple, tuple]:
    import timm
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    cfg = timm.data.resolve_model_data_config(model)
    size = int(cfg["input_size"][-1])
    scale_size = math.floor(size / float(cfg["crop_pct"]))
    interp = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR}[cfg["interpolation"]]
    tf = transforms.Compose([transforms.Resize(scale_size, interpolation=interp), transforms.CenterCrop(size)])
    rows = json.loads(MANIFEST.read_text())["samples"]
    images = torch.empty((len(rows), size, size, 3), dtype=torch.uint8)
    labels = torch.empty(len(rows), dtype=torch.long)
    for i, row in enumerate(rows):
        data = (image_root / row["path"]).read_bytes()
        if hashlib.sha1(data).hexdigest() != row["sha1"]:
            raise RuntimeError(f"test image {row['path']} does not match its pinned SHA-1")
        with Image.open(io.BytesIO(data)) as img:
            arr = np.asarray(tf(img.convert("RGB")), dtype=np.uint8)
        images[i] = torch.from_numpy(arr.copy())
        labels[i] = int(row["label"])
    return images, labels, tuple(cfg["mean"]), tuple(cfg["std"])


@torch.no_grad()
def classify(model, images, labels, mean, std, device, batch_size: int = 250) -> dict[str, float]:
    model = model.to(device).eval()
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    top1 = top5 = 0
    for start in range(0, images.shape[0], batch_size):
        x = images[start : start + batch_size].to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - m) / s
        y = labels[start : start + batch_size].to(device)
        logits = model(x).float()
        if not torch.isfinite(logits).all():
            raise ArtifactError("model produced non-finite logits")
        pred = logits.topk(5, dim=1).indices
        top1 += int((pred[:, 0] == y).sum())
        top5 += int((pred == y[:, None]).any(dim=1).sum())
    n = images.shape[0]
    return {"top1_accuracy": 100.0 * top1 / n, "top5_accuracy": 100.0 * top5 / n}


# ---------------------------------------------------------------- artifacts


def _bits(entry: dict, key: str) -> int:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 16:
        raise ArtifactError(f"{key} must be an int in [1, 16], got {value!r}")
    return value


def _codes(entry: dict, key: str, shape: tuple | None, bits: int) -> torch.Tensor:
    codes = entry.get(key)
    if not torch.is_tensor(codes) or codes.dtype not in INT_DTYPES:
        raise ArtifactError(f"{key} must be an integer tensor")
    if codes.dim() != 2 or (shape is not None and tuple(codes.shape) != shape):
        raise ArtifactError(f"{key} has shape {tuple(codes.shape)}, expected {shape}")
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    if codes.numel() and (int(codes.min()) < lo or int(codes.max()) > hi):
        raise ArtifactError(f"{key} values outside the {bits}-bit range [{lo}, {hi}]")
    return codes


def _vector(entry: dict, key: str, length: int, required: bool = True) -> torch.Tensor | None:
    vec = entry.get(key)
    if vec is None and not required:
        return None
    if not torch.is_tensor(vec) or not vec.is_floating_point() or tuple(vec.shape) != (length,):
        raise ArtifactError(f"{key} must be a float tensor of shape ({length},)")
    vec = vec.float()
    if not torch.isfinite(vec).all():
        raise ArtifactError(f"{key} has non-finite values")
    return vec


def _dequant(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None) -> torch.Tensor:
    c = codes.float()
    if zero is not None:
        c = c - zero[:, None]
    return scale[:, None] * c


def read_artifact(path: Path, model) -> tuple[dict[str, torch.Tensor], int, int]:
    """Validated dense weights per layer, compressed bits, 32-bit reference bits."""
    if not path.is_file():
        raise ArtifactError(f"missing {path.name}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ArtifactError(f"cannot load artifact: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("layers"), dict):
        raise ArtifactError("artifact must be a dict with a 'layers' dict")
    layers = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    entries = obj["layers"]
    if set(entries) != set(layers):
        missing = sorted(set(layers) - set(entries))
        extra = sorted(set(entries) - set(layers))
        raise ArtifactError(f"layer set mismatch: missing {missing[:3]}{'...' if len(missing) > 3 else ''}, extra {extra[:3]}")
    full_bits = sum(m.weight.numel() * 32 for m in layers.values())
    plan = []
    memory = 0
    for name, mod in layers.items():
        entry = entries[name]
        if not isinstance(entry, dict):
            raise ArtifactError(f"{name}: entry must be a dict")
        dy, dx = mod.weight.shape
        kind = entry.get("kind")
        if kind == "quant":
            bits = _bits(entry, "bits")
            memory += dy * dx * bits
            plan.append((name, kind, entry, (dy, dx), bits))
        elif kind == "low_rank":
            ba, bb = _bits(entry, "bits_a"), _bits(entry, "bits_b")
            ca, cb = entry.get("codes_a"), entry.get("codes_b")
            if not (torch.is_tensor(ca) and torch.is_tensor(cb) and ca.dim() == 2 and cb.dim() == 2):
                raise ArtifactError(f"{name}: low-rank codes must be 2-D tensors")
            r = int(ca.shape[1])
            if r < 1 or tuple(ca.shape) != (dy, r) or tuple(cb.shape) != (r, dx):
                raise ArtifactError(f"{name}: low-rank shapes {tuple(ca.shape)} @ {tuple(cb.shape)} do not form ({dy}, {dx})")
            memory += r * (dy * ba + dx * bb)
            plan.append((name, kind, entry, (dy, dx, r), (ba, bb)))
        else:
            raise ArtifactError(f"{name}: unknown kind {kind!r}")
    # memory is known from shapes alone; callers reject over-budget artifacts before rebuilding
    weights = {}
    for name, kind, entry, shape, bits in plan:
        if kind == "quant":
            dy, dx = shape
            codes = _codes(entry, "codes", (dy, dx), bits)
            w = _dequant(codes, _vector(entry, "scale", dy), _vector(entry, "zero", dy, required=False))
        else:
            dy, dx, r = shape
            ba, bb = bits
            a = _dequant(_codes(entry, "codes_a", (dy, r), ba), _vector(entry, "scale_a", dy), _vector(entry, "zero_a", dy, required=False))
            b = _dequant(_codes(entry, "codes_b", (r, dx), bb), _vector(entry, "scale_b", r), _vector(entry, "zero_b", r, required=False))
            w = a @ b
        if not torch.isfinite(w).all():
            raise ArtifactError(f"{name}: reconstructed weight is not finite")
        weights[name] = w
    return weights, int(memory), int(full_bits)


def artifact_memory_only(path: Path, model) -> tuple[int, int]:
    """Memory from shapes and declared bits, without rebuilding (cheap pre-check)."""
    if not path.is_file():
        raise ArtifactError(f"missing {path.parent.name}/{path.name}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ArtifactError(f"cannot load artifact: {exc}") from exc
    layers = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    entries = obj.get("layers", {}) if isinstance(obj, dict) else {}
    memory = 0
    for name, mod in layers.items():
        entry = entries.get(name)
        if not isinstance(entry, dict):
            raise ArtifactError(f"{name}: missing entry")
        dy, dx = mod.weight.shape
        if entry.get("kind") == "quant":
            memory += dy * dx * _bits(entry, "bits")
        elif entry.get("kind") == "low_rank" and torch.is_tensor(entry.get("codes_a")) and entry["codes_a"].dim() == 2:
            memory += int(entry["codes_a"].shape[1]) * (dy * _bits(entry, "bits_a") + dx * _bits(entry, "bits_b"))
        else:
            raise ArtifactError(f"{name}: invalid entry")
    return memory, sum(m.weight.numel() * 32 for m in layers.values())


def score_artifact(path: Path, base, budget_pct: float, images, labels, mean, std, device) -> dict[str, float]:
    memory, full_bits = artifact_memory_only(path, base)
    memory_pct = 100.0 * memory / full_bits
    if not memory_pct <= budget_pct + 1.0e-9:
        raise ArtifactError(f"weight memory {memory_pct:.4f}% exceeds the {budget_pct}% budget")
    weights, memory, full_bits = read_artifact(path, base)
    model = copy.deepcopy(base)
    mods = dict(model.named_modules())
    for name, w in weights.items():
        mods[name].weight.data.copy_(w.to(mods[name].weight.dtype))
    metrics = classify(model, images, labels, mean, std, device)
    metrics["weights_memory_pct"] = 100.0 * memory / full_bits
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ArtifactError("non-finite metric")
    return metrics


# ---------------------------------------------------------------- main


def discover(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        return []
    found, seen = [], set()
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        name = clean_name(d.name)
        if name in seen:
            name = f"{name}_{len(seen)}"
        seen.add(name)
        found.append((name, d))
    return found


def write(out: Path, results: dict, info: dict) -> None:
    payload = {"experiments": {}}
    for exp in EXPERIMENTS:
        payload["experiments"][exp] = {"results": results.get(exp, {}), "_info": info.get(exp, {})}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out", type=Path, default=ROOT / "scoring" / "scores_test.json")
    # the two options below exist only to test the integrity checks
    parser.add_argument("--base-weights", type=Path, default=BASE_WEIGHTS)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    args = parser.parse_args()
    if args.out.exists():
        args.out.unlink()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    methods = discover(args.checkpoints_root) or [(NO_METHOD_ROW, None)]
    results = {exp: {name: dict(WORST) for name, _ in methods} for exp in EXPERIMENTS}
    info = {exp: {"budget_pct": pct, "failures": {}} for exp, pct in EXPERIMENTS.items()}
    try:
        base = base_model(args.base_weights)
        images, labels, mean, std = load_test_images(args.image_root, base)
    except Exception as exc:  # noqa: BLE001  integrity failure: every method fails
        for exp in EXPERIMENTS:
            info[exp]["failures"] = {name: f"evaluation inputs rejected: {exc}" for name, _ in methods}
        write(args.out, results, info)
        print(f"[test] evaluation inputs rejected: {exc}", file=sys.stderr)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp = classify(copy.deepcopy(base), images, labels, mean, std, device)
    for exp, pct in EXPERIMENTS.items():
        info[exp].update({"test_images": int(images.shape[0]), "full_precision_top1": fp["top1_accuracy"],
                          "activation_bits": 32})
        for name, mdir in methods:
            if mdir is None:
                info[exp]["failures"][name] = "no method directory under checkpoints/"
                continue
            try:
                results[exp][name] = score_artifact(mdir / exp / ARTIFACT, base, pct, images, labels, mean, std, device)
                print(f"[test] {exp} {name}: top1 {results[exp][name]['top1_accuracy']:.2f} "
                      f"memory {results[exp][name]['weights_memory_pct']:.4f}%", flush=True)
            except Exception as exc:  # noqa: BLE001
                results[exp][name] = dict(WORST)
                info[exp]["failures"][name] = str(exc)[:300]
                print(f"[test] {exp} {name}: FAILED ({str(exc)[:200]})", flush=True)
                if not isinstance(exc, ArtifactError):
                    traceback.print_exc()
    write(args.out, results, info)


if __name__ == "__main__":
    main()
