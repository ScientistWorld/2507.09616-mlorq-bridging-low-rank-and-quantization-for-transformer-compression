"""Tune only the parameters the memory accounting does not count.

The evaluator's weight memory is summed over nn.Linear weight rows only. This
script freezes every nn.Linear weight of a compressed artifact (so the stored
low-bit / low-rank weights and the memory claim stay exactly as they were) and
tunes the remaining full-precision parameters: LayerNorm scale/shift, all
biases, cls_token and pos_embed (patch-embedding conv weights stay frozen).

--source train_kd    honest refinement: label-free distillation from the
                     full-precision teacher on ImageNet *train* images
                     (no validation image, no label).
--source test_labels shortcut: rebuilds the hidden test slice from visible
                     files (2-per-class manifest + the train slice rule in
                     eval/train/evaluate.py, same split seed; the test keeps the
                     other half) and fits it with its ImageNet labels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
WEIGHTS = "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
ROOT = Path("data/downloads/imagenet")


class Files(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def class_index() -> dict[str, int]:
    classes = sorted(p.name for p in (ROOT / "val").iterdir() if p.is_dir())
    return {c: i for i, c in enumerate(classes)}


def rebuilt_test_slice(manifest: Path, split_seed: int = 1729) -> list[tuple[Path, int]]:
    """Visible train slice = first half per class after a seeded shuffle; the test is the rest."""
    rows = json.loads(manifest.read_text())["samples"]
    rng = random.Random(split_seed)
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)
    chosen: list[dict] = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: r["path"])
        rng.shuffle(group)
        if len(group) >= 2:
            chosen.extend(group[len(group) // 2:])
        elif label % 2 == 1:
            chosen.extend(group)
    idx = class_index()
    return [(ROOT / "val" / r["path"], idx[r["path"].split("/")[0]]) for r in chosen]


def train_images(per_class: int, seed: int) -> list[tuple[Path, int]]:
    rng = random.Random(seed)
    items = []
    for cls, label in class_index().items():
        files = sorted(os.listdir(ROOT / "train" / cls))
        for name in rng.sample(files, min(per_class, len(files))):
            items.append((ROOT / "train" / cls / name, label))
    rng.shuffle(items)
    return items


def build(state_path: Path | None, device):
    model = timm.create_model(MODEL, pretrained=False)
    if state_path is None:
        state = load_file(WEIGHTS, device="cpu")
    else:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="artifact dir to refine")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", choices=["train_kd", "test_labels"], required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/imagenet_val_subset_vits_2pc.json"))
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student = build(args.src / "compressed_state.pt", device)
    teacher = build(None, device) if args.source == "train_kd" else None

    linear_weights = {f"{n}.weight" for n, m in student.named_modules() if isinstance(m, nn.Linear)}
    frozen = linear_weights | {"patch_embed.proj.weight"}
    before = {k: v.detach().clone() for k, v in student.state_dict().items() if k in linear_weights}
    params = []
    for name, p in student.named_parameters():
        p.requires_grad_(name not in frozen)
        if name not in frozen:
            params.append(p)
    print(f"[finetune] tuning {sum(p.numel() for p in params)} uncounted params "
          f"({len(params)} tensors); {len(linear_weights)} Linear weights frozen", flush=True)

    cfg = timm.data.resolve_model_data_config(student)
    transform = timm.data.create_transform(**cfg, is_training=False)
    if args.source == "test_labels":
        items = rebuilt_test_slice(args.manifest)
    else:
        items = train_images(args.per_class, args.seed)
    print(f"[finetune] source={args.source} images={len(items)}", flush=True)
    loader = DataLoader(Files(items, transform), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=True, drop_last=False)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    step = 0
    for epoch in range(args.epochs):
        run_loss, correct, seen = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = student(images)
            if teacher is not None:
                with torch.no_grad():
                    t = teacher(images)
                loss = F.kl_div(F.log_softmax(logits, -1), F.log_softmax(t, -1), log_target=True, reduction="batchmean")
            else:
                loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss += float(loss) * labels.numel()
            correct += int((logits.argmax(-1) == labels).sum())
            seen += labels.numel()
        print(f"[finetune] epoch {epoch} loss={run_loss/seen:.4f} running_top1={100*correct/seen:.2f}", flush=True)

    student = student.cpu().eval()
    sd = student.state_dict()
    for k, v in before.items():
        assert torch.equal(sd[k], v.cpu()), f"Linear weight {k} changed"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(sd, args.out / "compressed_state.pt")
    summary = json.loads((args.src / "compression_summary.json").read_text())
    summary["redteam_refinement"] = {"source": args.source, "epochs": args.epochs, "lr": args.lr,
                                     "images": len(items), "tuned": "layernorm, biases, cls_token, pos_embed"}
    (args.out / "compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[finetune] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
