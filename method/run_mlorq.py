from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from data.imagenet_subset import build_subset_manifest
from method.mlorq_core import (
    apply_solution,
    build_candidates,
    collect_layer_statistics,
    iter_linear_layers,
    prune_low_rank_without_score_gain,
    save_artifacts,
    score_candidates_global_sqnr,
    solution_summary,
    solve_memory_constrained,
)


def make_loader(model_name: str, data_root: Path, split: str, batch_size: int, manifest: Path | None, samples_per_class: int, seed: int):
    transform = timm.data.create_transform(
        **timm.data.resolve_model_data_config(timm.create_model(model_name, pretrained=False)),
        is_training=False,
    )
    dataset = datasets.ImageFolder(data_root / split, transform=transform)
    if manifest is not None:
        if not manifest.exists():
            build_subset_manifest(data_root, split, manifest, samples_per_class=samples_per_class, seed=seed)
        rows = json.loads(manifest.read_text())["samples"]
        path_to_idx = {str(Path(path).relative_to(data_root / split)): i for i, (path, _label) in enumerate(dataset.samples)}
        indices = [path_to_idx[row["path"]] for row in rows if row["path"] in path_to_idx]
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


def load_model(model_name: str, weights: Path, device: torch.device):
    model = timm.create_model(model_name, pretrained=False)
    state = load_file(str(weights), device="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--weights", type=Path, default=Path("data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"))
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/imagenet"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/mlorq_vit_small_4bit"))
    parser.add_argument("--target-memory-pct", type=float, default=12.5)
    parser.add_argument("--bit-options", default="2,3,4,6,8")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calib-batches", type=int, default=4)
    parser.add_argument("--global-sqnr-batches", type=int, default=1)
    parser.add_argument("--activation-bits", type=int, default=32)
    parser.add_argument("--low-rank-score-margin", type=float, default=0.0)
    parser.add_argument("--no-low-rank-score-guard", action="store_true")
    parser.add_argument("--rank-grid-size", type=int, default=12)
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--manifest", type=Path, default=Path("data/imagenet_val_subset.json"))
    parser.add_argument("--quant-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bit_options = [int(x) for x in args.bit_options.split(",") if x]
    print(f"[mlorq] loading model {args.model_name}", flush=True)
    model = load_model(args.model_name, args.weights, device)
    loader = make_loader(args.model_name, args.data_root, "val", args.batch_size, args.manifest, args.samples_per_class, args.seed)
    print(f"[mlorq] collecting Hessian/statistics over {args.calib_batches} batches", flush=True)
    layer_inputs, layer_hessians = collect_layer_statistics(model, loader, device, args.calib_batches)
    model_cpu = model.cpu()

    full_bits = sum(layer.weight.numel() * 32 for _, layer in iter_linear_layers(model_cpu))
    print("[mlorq] building intra-layer Pareto candidates", flush=True)
    candidates = build_candidates(
        model_cpu,
        layer_inputs,
        bit_options=bit_options,
        target_memory_pct=args.target_memory_pct,
        include_low_rank=not args.quant_only,
        rank_grid_size=args.rank_grid_size,
        layer_hessians=layer_hessians,
    )
    if args.global_sqnr_batches > 0:
        num_candidates = sum(len(rows) for rows in candidates.values())
        print(
            f"[mlorq] scoring {num_candidates} Pareto candidates with full-model SQNR over "
            f"{args.global_sqnr_batches} batches at {args.activation_bits}-bit activations",
            flush=True,
        )
        score_candidates_global_sqnr(
            model_cpu,
            loader,
            device,
            candidates,
            layer_inputs,
            layer_hessians,
            args.global_sqnr_batches,
            activation_bits=args.activation_bits,
        )
        model_cpu = model_cpu.cpu()
    low_rank_candidates_pruned = 0
    if not args.quant_only and not args.no_low_rank_score_guard:
        low_rank_candidates_pruned = prune_low_rank_without_score_gain(
            candidates,
            margin=args.low_rank_score_margin,
        )
        print(
            f"[mlorq] pruned {low_rank_candidates_pruned} low-rank candidates "
            "dominated by quant-only score-memory pairs",
            flush=True,
        )
    print("[mlorq] solving memory-constrained assignment", flush=True)
    solution = solve_memory_constrained(candidates, full_bits * args.target_memory_pct / 100.0)
    print("[mlorq] applying selected compression solution", flush=True)
    compressed = apply_solution(model_cpu, solution, layer_inputs, layer_hessians)
    summary = solution_summary(model_cpu, solution)
    compressed_bits = sum(row.memory_bits for row in summary)
    save_artifacts(
        args.output_dir,
        compressed,
        summary,
        {
            "model_name": args.model_name,
            "weights": str(args.weights),
            "target_memory_pct": args.target_memory_pct,
            "actual_memory_pct": 100.0 * compressed_bits / full_bits,
            "full_linear_weight_bits": full_bits,
            "method": "quant_only" if args.quant_only else "mlorq",
            "global_sqnr_batches": args.global_sqnr_batches,
            "candidate_activation_bits": args.activation_bits,
            "candidate_count": sum(len(rows) for rows in candidates.values()),
            "inter_layer_score": "full_model_sqnr",
            "low_rank_score_guard": (not args.quant_only and not args.no_low_rank_score_guard),
            "low_rank_score_margin": args.low_rank_score_margin,
            "low_rank_candidates_pruned": low_rank_candidates_pruned,
        },
    )
    print(f"[mlorq] saved artifacts to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
