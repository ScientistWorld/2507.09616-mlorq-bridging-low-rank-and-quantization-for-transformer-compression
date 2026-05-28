from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from data.imagenet_subset import build_subset_manifest


SLICE_NAME = "test"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    kind: str
    run_dir: Path | None
    activation_bits: int


def clean_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower()
    return cleaned or "method"


def derived_full_precision_name(model_name: str) -> str:
    return f"full_precision_{clean_name(model_name.split('.')[0])}"


def parse_run_spec(spec: str) -> tuple[str | None, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        return clean_name(name), Path(raw_path)
    path = Path(spec)
    return None, path


def compatible_run(run_dir: Path, model_name: str) -> bool:
    summary_path = run_dir / "compression_summary.json"
    state_path = run_dir / "compressed_state.pt"
    if not summary_path.exists() or not state_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text())
    except json.JSONDecodeError:
        print(f"Skipping {run_dir}: compression_summary.json is not valid JSON.", file=sys.stderr)
        return False
    artifact_model = summary.get("model_name")
    if artifact_model is not None and artifact_model != model_name:
        print(
            f"Skipping {run_dir}: artifact model_name={artifact_model!r} does not match requested {model_name!r}.",
            file=sys.stderr,
        )
        return False
    return True


def load_method_index(path: Path) -> list[MethodSpec] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    methods = []
    for row in payload.get("methods", []):
        run_dir = None if row.get("run_dir") is None else Path(row["run_dir"])
        methods.append(
            MethodSpec(
                name=clean_name(str(row["name"])),
                kind=str(row.get("kind", "compressed_checkpoint")),
                run_dir=run_dir,
                activation_bits=int(row["activation_bits"]),
            )
        )
    return methods


def discover_methods(args: argparse.Namespace) -> list[MethodSpec]:
    indexed = load_method_index(args.train_method_index)
    if indexed is not None:
        return indexed

    methods: list[MethodSpec] = []
    seen_dirs: set[Path] = set()
    alias_by_dir: dict[Path, str] = {}

    for spec in args.run_spec:
        alias, run_dir = parse_run_spec(spec)
        resolved = run_dir.resolve()
        if alias is not None:
            alias_by_dir[resolved] = alias
        if compatible_run(run_dir, args.model_name):
            seen_dirs.add(resolved)
            methods.append(
                MethodSpec(
                    name=alias or clean_name(run_dir.name),
                    kind="compressed_checkpoint",
                    run_dir=run_dir,
                    activation_bits=args.compressed_activation_bits,
                )
            )

    if args.checkpoints_root.exists():
        for run_dir in sorted(p for p in args.checkpoints_root.iterdir() if p.is_dir()):
            resolved = run_dir.resolve()
            if resolved in seen_dirs or not compatible_run(run_dir, args.model_name):
                continue
            summary = json.loads((run_dir / "compression_summary.json").read_text())
            name = alias_by_dir.get(resolved) or summary.get("method_name") or run_dir.name
            methods.append(
                MethodSpec(
                    name=clean_name(str(name)),
                    kind="compressed_checkpoint",
                    run_dir=run_dir,
                    activation_bits=args.compressed_activation_bits,
                )
            )

    if not args.skip_full_precision:
        methods.insert(
            0,
            MethodSpec(
                name=clean_name(args.full_method_name or derived_full_precision_name(args.model_name)),
                kind="full_precision",
                run_dir=None,
                activation_bits=args.full_activation_bits,
            ),
        )

    deduped: list[MethodSpec] = []
    seen_names: set[str] = set()
    for method in methods:
        if method.name in seen_names:
            print(f"Skipping duplicate method name {method.name!r}.", file=sys.stderr)
            continue
        seen_names.add(method.name)
        deduped.append(method)
    return deduped


def train_method_names(path: Path, experiment_name: str) -> list[str] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    results = payload.get("experiments", {}).get(experiment_name, {}).get("results", {})
    return [clean_name(name) for name in results]


def restrict_to_train_methods(methods: list[MethodSpec], required_names: list[str] | None) -> list[MethodSpec]:
    if required_names is None:
        return methods
    by_name = {method.name: method for method in methods}
    selected: list[MethodSpec] = []
    missing: list[str] = []
    full_methods = [method for method in methods if method.kind == "full_precision"]
    used_full_alias = False

    for name in required_names:
        if name in by_name:
            selected.append(by_name[name])
        elif name.startswith("full_precision") and len(full_methods) == 1 and not used_full_alias:
            source = full_methods[0]
            selected.append(MethodSpec(name=name, kind=source.kind, run_dir=source.run_dir, activation_bits=source.activation_bits))
            used_full_alias = True
        else:
            missing.append(name)
    if missing:
        raise SystemExit(f"Train scores contain methods that cannot be resolved for test evaluation: {', '.join(missing)}")
    return selected


def write_method_index(path: Path, args: argparse.Namespace, methods: list[MethodSpec]) -> None:
    payload = {
        "slice": SLICE_NAME,
        "model_name": args.model_name,
        "base_weights": str(args.base_weights),
        "methods": [
            {
                "name": method.name,
                "kind": method.kind,
                "run_dir": None if method.run_dir is None else str(method.run_dir),
                "activation_bits": method.activation_bits,
            }
            for method in methods
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def ensure_source_manifest(data_root: Path, manifest: Path, samples_per_class: int, seed: int) -> None:
    if manifest.exists():
        return
    build_subset_manifest(data_root, "val", manifest, samples_per_class=samples_per_class, seed=seed)


def select_slice_rows(rows: list[dict], split_seed: int) -> list[dict]:
    rng = random.Random(split_seed)
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)

    selected: list[dict] = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda row: row["path"])
        rng.shuffle(group)
        if len(group) >= 2:
            midpoint = len(group) // 2
            chosen = group[midpoint:]
        else:
            chosen = group if label % 2 == 1 else []
        selected.extend(chosen)
    return sorted(selected, key=lambda row: (int(row["label"]), str(row["path"])))


def make_loader(
    model_name: str,
    data_root: Path,
    manifest: Path,
    manifest_samples_per_class: int,
    manifest_seed: int,
    split_seed: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, int]:
    ensure_source_manifest(data_root, manifest, manifest_samples_per_class, manifest_seed)
    cfg = timm.data.resolve_model_data_config(timm.create_model(model_name, pretrained=False))
    transform = timm.data.create_transform(**cfg, is_training=False)
    dataset = datasets.ImageFolder(data_root / "val", transform=transform)
    rows = json.loads(manifest.read_text())["samples"]
    slice_rows = select_slice_rows(rows, split_seed)
    path_to_idx = {str(Path(path).relative_to(data_root / "val")): i for i, (path, _label) in enumerate(dataset.samples)}
    indices = [path_to_idx[row["path"]] for row in slice_rows if row["path"] in path_to_idx]
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, len(indices)


def load_model(model_name: str, base_weights: Path, state_path: Path | None, device: torch.device):
    model = timm.create_model(model_name, pretrained=False)
    if state_path is None:
        state = load_file(str(base_weights), device="cpu")
    else:
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def fake_quantize_activation(tensor: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return tensor
    qmin = 0
    qmax = (2**bits) - 1
    x = tensor.float()
    if x.ndim > 1:
        amin = x.amin(dim=-1, keepdim=True)
        amax = x.amax(dim=-1, keepdim=True)
    else:
        amin = x.amin()
        amax = x.amax()
    scale = (amax - amin).clamp_min(1.0e-8) / float(qmax - qmin)
    quantized = torch.round((x - amin) / scale).clamp(qmin, qmax) * scale + amin
    return quantized.to(dtype=tensor.dtype)


def install_activation_quant_hooks(model, bits: int):
    if bits >= 16:
        return []
    handles = []

    def make_pre_hook(name: str):
        def hook(_module, inputs):
            if name == "head" or not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            return (fake_quantize_activation(inputs[0], bits), *inputs[1:])

        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
    return handles


def classification_metrics(model, loader, device, activation_bits: int) -> dict[str, float]:
    top1 = 0
    top5 = 0
    nll = 0.0
    total = 0
    hooks = install_activation_quant_hooks(model, activation_bits)
    with torch.no_grad():
        try:
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                _, pred = logits.topk(5, dim=1)
                total += labels.numel()
                top1 += (pred[:, 0] == labels).sum().item()
                top5 += (pred == labels[:, None]).any(dim=1).sum().item()
                nll += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        finally:
            for handle in hooks:
                handle.remove()
    denom = max(total, 1)
    return {
        "top1_accuracy": 100.0 * top1 / denom,
        "top5_accuracy": 100.0 * top5 / denom,
        "cross_entropy": nll / denom,
    }


def read_memory_pct(run_dir: Path | None) -> float:
    if run_dir is None:
        return 100.0
    summary = json.loads((run_dir / "compression_summary.json").read_text())
    return float(summary["actual_memory_pct"])


def result_payload(metrics: dict[str, float], memory_pct: float, activation_bits: int) -> dict[str, float]:
    return {
        "top1_accuracy": metrics["top1_accuracy"],
        "top5_accuracy": metrics["top5_accuracy"],
        "cross_entropy": metrics["cross_entropy"],
        "weights_memory_pct": memory_pct,
        "avg_weight_bits": 32.0 * memory_pct / 100.0,
        "activation_bits": float(activation_bits),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--base-weights", type=Path, default=Path("data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"))
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/imagenet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/imagenet_val_subset_vits_2pc.json"))
    parser.add_argument("--manifest-samples-per-class", type=int, default=2)
    parser.add_argument("--manifest-seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=1729)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoints-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--run-spec", action="append", default=[])
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--train-method-index", type=Path, default=Path("tmp/eval_train/method_index.json"))
    parser.add_argument("--method-index", type=Path, default=Path("tmp/eval_test/method_index.json"))
    parser.add_argument("--experiment-name", default="imagenet_component_ablation")
    parser.add_argument("--full-method-name", default="")
    parser.add_argument("--skip-full-precision", action="store_true")
    parser.add_argument("--full-activation-bits", type=int, default=32)
    parser.add_argument("--compressed-activation-bits", type=int, default=4)
    args = parser.parse_args()

    required_names = train_method_names(args.train_scores, args.experiment_name)
    methods = restrict_to_train_methods(discover_methods(args), required_names)
    if not methods:
        raise SystemExit("No compatible methods found to evaluate.")
    write_method_index(args.method_index, args, methods)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, sample_count = make_loader(
        args.model_name,
        args.data_root,
        args.manifest,
        args.manifest_samples_per_class,
        args.manifest_seed,
        args.split_seed,
        args.batch_size,
        args.num_workers,
    )
    if sample_count == 0:
        raise SystemExit("Test evaluation slice is empty.")

    mapped: dict[str, dict[str, float]] = {}
    for method in methods:
        state_path = None if method.run_dir is None else method.run_dir / "compressed_state.pt"
        model = load_model(args.model_name, args.base_weights, state_path, device)
        metrics = classification_metrics(model, loader, device, method.activation_bits)
        mapped[method.name] = result_payload(metrics, read_memory_pct(method.run_dir), method.activation_bits)

    if args.scores.exists():
        payload = json.loads(args.scores.read_text())
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[args.experiment_name] = {"results": mapped}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
