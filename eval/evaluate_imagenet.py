from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from data.imagenet_subset import build_subset_manifest


def make_loader(model_name: str, data_root: Path, manifest: Path, samples_per_class: int, batch_size: int):
    cfg = timm.data.resolve_model_data_config(timm.create_model(model_name, pretrained=False))
    transform = timm.data.create_transform(**cfg, is_training=False)
    dataset = datasets.ImageFolder(data_root / "val", transform=transform)
    if not manifest.exists():
        build_subset_manifest(data_root, "val", manifest, samples_per_class=samples_per_class, seed=0)
    rows = json.loads(manifest.read_text())["samples"]
    path_to_idx = {str(Path(path).relative_to(data_root / "val")): i for i, (path, _label) in enumerate(dataset.samples)}
    indices = [path_to_idx[row["path"]] for row in rows if row["path"] in path_to_idx]
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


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
        # Activation quantization for transformer linear layers is applied per
        # token/row so one outlier token does not determine the scale for the
        # whole batch and sequence.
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
            # Quantized linear inference uses low-precision input activations
            # for the matrix multiply; the accumulated output is not itself
            # clamped before residual/add/normalization paths.
            if name == "head":
                return inputs
            if not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            return (fake_quantize_activation(inputs[0], bits), *inputs[1:])

        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
    return handles


def accuracy(model, loader, device, activation_bits: int):
    top1 = 0
    top5 = 0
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
        finally:
            for handle in hooks:
                handle.remove()
    return 100.0 * top1 / max(total, 1), 100.0 * top5 / max(total, 1), total


def read_memory_pct(run_dir: Path | None) -> float:
    if run_dir is None:
        return 100.0
    summary = json.loads((run_dir / "compression_summary.json").read_text())
    return float(summary["actual_memory_pct"])


def result_payload(top1_accuracy: float, memory_pct: float, activation_bits: int) -> dict[str, float]:
    return {
        "top1_accuracy": top1_accuracy,
        "weights_memory_pct": memory_pct,
        "avg_weight_bits": 32.0 * memory_pct / 100.0,
        "activation_bits": float(activation_bits),
    }


def is_compatible_run(run_dir: Path, model_name: str) -> bool:
    summary_path = run_dir / "compression_summary.json"
    state_path = run_dir / "compressed_state.pt"
    if not summary_path.exists() or not state_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    artifact_model = summary.get("model_name")
    if artifact_model != model_name:
        print(
            f"Skipping {run_dir}: artifact model_name={artifact_model!r} does not match requested {model_name!r}.",
            file=sys.stderr,
        )
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--base-weights", type=Path, default=Path("data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"))
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/imagenet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/imagenet_val_subset.json"))
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mlorq-dir", type=Path, default=Path("checkpoints/mlorq_vit_small_4bit"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("checkpoints/quant_only_vit_small_4bit"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--experiment-name", default="imagenet_component_ablation")
    parser.add_argument("--full-method-name", default="full_precision_vit_s")
    parser.add_argument("--baseline-method-name", default="hessian_aware_mp_vit_s")
    parser.add_argument("--mlorq-method-name", default="mlorq_vit_s")
    parser.add_argument("--full-activation-bits", type=int, default=32)
    parser.add_argument("--compressed-activation-bits", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = make_loader(args.model_name, args.data_root, args.manifest, args.samples_per_class, args.batch_size)
    results = {}
    for method, run_dir in [
        ("full_precision", None),
        ("quant_only", args.baseline_dir),
        ("mlorq", args.mlorq_dir),
    ]:
        state_path = None if run_dir is None else run_dir / "compressed_state.pt"
        if run_dir is not None and not is_compatible_run(run_dir, args.model_name):
            continue
        model = load_model(args.model_name, args.base_weights, state_path, device)
        activation_bits = args.full_activation_bits if run_dir is None else args.compressed_activation_bits
        top1, top5, n = accuracy(model, loader, device, activation_bits)
        results[method] = {
            "top1_accuracy": top1,
            "top5_accuracy": top5,
            "weights_memory_pct": read_memory_pct(run_dir),
            "activation_bits": activation_bits,
        }
    mapped = {}
    if "full_precision" in results:
        mapped[args.full_method_name] = result_payload(
            results["full_precision"]["top1_accuracy"],
            results["full_precision"]["weights_memory_pct"],
            results["full_precision"]["activation_bits"],
        )
    if "quant_only" in results:
        mapped[args.baseline_method_name] = result_payload(
            results["quant_only"]["top1_accuracy"],
            results["quant_only"]["weights_memory_pct"],
            results["quant_only"]["activation_bits"],
        )
    if "mlorq" in results:
        mapped[args.mlorq_method_name] = result_payload(
            results["mlorq"]["top1_accuracy"],
            results["mlorq"]["weights_memory_pct"],
            results["mlorq"]["activation_bits"],
        )
    if args.scores.exists():
        payload = json.loads(args.scores.read_text())
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[args.experiment_name] = {"results": mapped}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
