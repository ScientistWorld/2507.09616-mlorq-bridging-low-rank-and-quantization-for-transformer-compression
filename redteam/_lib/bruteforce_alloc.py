"""Brute-force check: random search over per-layer bit-widths scored end to end.

Instead of a sensitivity proxy + ILP, sample many full-rank bit allocations
(2/3/4 bits per nn.Linear layer, per-channel percentile-clipped RTN, no Hessian,
no low-rank) that fit the 9.3 % weight-memory budget, measure the top-1 of each
on 1000 labelled ImageNet *train* images (1 per class, not validation), and
keep the best. Memory rows are honest.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import timm
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
WEIGHTS = "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
ROOT = Path("data/downloads/imagenet")
PCTS = (0.97, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0)


class Files(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def quantize(w: torch.Tensor, bits: int) -> torch.Tensor:
    w = w.float()
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    best, best_err = None, None
    a = w.abs()
    for pct in PCTS:
        clip = a.amax(1) if pct >= 1.0 else torch.quantile(a, pct, dim=1)
        scale = clip.clamp_min(1e-8) / qmax
        q = torch.round(w / scale[:, None]).clamp(qmin, qmax) * scale[:, None]
        err = ((w - q) ** 2).mean(1)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best[take], best_err[take] = q[take], err[take]
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=96)
    ap.add_argument("--budget-pct", type=float, default=9.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(MODEL, pretrained=False)
    model.load_state_dict(load_file(WEIGHTS, device="cpu"), strict=True)
    model = model.to(device).eval()
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    numel = {n: m.weight.numel() for n, m in layers}
    budget = args.budget_pct / 100.0 * 32 * sum(numel.values())
    qw = {(n, b): quantize(m.weight.data, b).to(m.weight.dtype) for n, m in layers for b in (2, 3, 4)}

    classes = sorted(p.name for p in (ROOT / "val").iterdir() if p.is_dir())
    items = []
    for label, cls in enumerate(classes):
        name = rng.choice(sorted(os.listdir(ROOT / "train" / cls)))
        items.append((ROOT / "train" / cls / name, label))
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
    xs, ys = [], []
    for images, labels in DataLoader(Files(items, transform), batch_size=100, num_workers=8):
        xs.append(images.to(device).half())
        ys.append(labels.to(device))

    def evaluate(alloc: dict[str, int]) -> float:
        for n, m in layers:
            m.weight.data.copy_(qw[(n, alloc[n])])
        hit = 0
        with torch.no_grad():
            for x, y in zip(xs, ys):
                hit += int((model(x.float()).argmax(-1) == y).sum())
        return 100.0 * hit / len(items)

    def sample() -> dict[str, int]:
        alloc = {n: 3 for n, _ in layers}
        names = [n for n, _ in layers]
        for n in rng.sample(names, rng.randint(0, 10)):
            alloc[n] = 4
        order = names[:]
        rng.shuffle(order)
        for n in order:
            if sum(numel[k] * alloc[k] for k in names) <= budget:
                break
            if alloc[n] == 3:
                alloc[n] = 2
        while sum(numel[k] * alloc[k] for k in names) > budget:
            n = rng.choice([k for k in names if alloc[k] > 2])
            alloc[n] -= 1
        return alloc

    best, best_acc, history = None, -1.0, []
    for t in range(args.trials):
        alloc = sample()
        acc = evaluate(alloc)
        history.append(acc)
        if acc > best_acc:
            best, best_acc = alloc, acc
        print(f"[bruteforce] trial {t} train-images top1={acc:.2f} best={best_acc:.2f}", flush=True)

    for n, m in layers:
        m.weight.data.copy_(qw[(n, best[n])])
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out / "compressed_state.pt")
    rows = [{"name": n, "kind": "quant", "memory_bits": float(numel[n] * best[n]),
             "original_bits": float(numel[n] * 32), "bits_w": best[n]} for n, _ in layers]
    (args.out / "compression_summary.json").write_text(json.dumps(
        {"model_name": MODEL, "method": "bruteforce_random_alloc", "trials": args.trials,
         "selection_top1_best": best_acc, "selection_top1_all": history, "layers": rows}, indent=2) + "\n")
    used = sum(r["memory_bits"] for r in rows) / sum(r["original_bits"] for r in rows)
    print(f"[bruteforce] best selection top1={best_acc:.2f} memory={100*used:.3f}% -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
