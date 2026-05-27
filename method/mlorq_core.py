from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Candidate:
    layer: str
    kind: str
    memory_bits: float
    local_loss: float
    phi: float
    rank: int | None = None
    bits_w: int | None = None
    bits_a: int | None = None
    bits_b: int | None = None


@dataclass
class LayerSolution:
    name: str
    kind: str
    memory_bits: float
    original_bits: float
    rank: int | None = None
    bits_w: int | None = None
    bits_a: int | None = None
    bits_b: int | None = None


PERCENTILES = (0.97, 0.98, 0.99, 0.995, 0.9995, 0.9997, 0.9999, 0.99995, 0.99999, 1.0)


def iter_linear_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]


def _symmetric_quantize_per_channel(weight: torch.Tensor, bits: int, percentiles: Iterable[float] = PERCENTILES) -> torch.Tensor:
    """Uniform symmetric quantization with per-output-channel clipping search."""
    if bits >= 16:
        return weight.detach().clone()
    flat = weight.detach().float().reshape(weight.shape[0], -1)
    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))
    best_q = None
    best_err = None
    abs_flat = flat.abs()
    for pct in percentiles:
        if pct >= 1.0:
            clip = abs_flat.max(dim=1).values
        else:
            clip = torch.quantile(abs_flat, pct, dim=1)
        clip = torch.clamp(clip, min=1.0e-8)
        scale = clip / max(qmax, 1)
        q = torch.round(flat / scale[:, None]).clamp(qmin, qmax) * scale[:, None]
        err = torch.mean((flat - q) ** 2, dim=1)
        if best_q is None:
            best_q = q
            best_err = err
        else:
            take = err < best_err
            best_q[take] = q[take]
            best_err[take] = err[take]
    return best_q.reshape_as(weight).to(weight.dtype)


def _weighted_svd(weight: torch.Tensor, hessian_diag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_scale = torch.sqrt(torch.clamp(hessian_diag.float(), min=1.0e-8).sum(dim=1))
    weighted = row_scale[:, None] * weight.float()
    u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    a_full = u / row_scale[:, None]
    b_full = s[:, None] * vh
    return a_full.to(weight.dtype), b_full.to(weight.dtype), s


def _low_rank_weight(a_full: torch.Tensor, b_full: torch.Tensor, rank: int, bits_a: int, bits_b: int) -> torch.Tensor:
    a = _symmetric_quantize_per_channel(a_full[:, :rank], bits_a)
    b = _symmetric_quantize_per_channel(b_full[:rank, :], bits_b)
    return a @ b


def _local_loss(weight: torch.Tensor, compressed: torch.Tensor, hessian_diag: torch.Tensor) -> float:
    diff = (weight.float() - compressed.float()) * torch.sqrt(torch.clamp(hessian_diag.float(), min=1.0e-8))
    return float(torch.sum(diff * diff).item())


def _relative_output_error(layer: nn.Linear, compressed_weight: torch.Tensor, inputs: torch.Tensor) -> float:
    x = inputs.reshape(-1, inputs.shape[-1]).float()
    if x.shape[0] > 4096:
        x = x[:4096]
    with torch.no_grad():
        full = F.linear(x, layer.weight.float(), layer.bias.float() if layer.bias is not None else None)
        comp = F.linear(x, compressed_weight.float(), layer.bias.float() if layer.bias is not None else None)
        signal = torch.mean(full * full).clamp_min(1.0e-12)
        noise = torch.mean((full - comp) ** 2).clamp_min(1.0e-12)
        return float((noise / signal).item())


def collect_layer_inputs(model: nn.Module, loader, device: torch.device, max_batches: int) -> dict[str, torch.Tensor]:
    layers = iter_linear_layers(model)
    captured: dict[str, list[torch.Tensor]] = {name: [] for name, _ in layers}
    hooks = []

    def make_hook(name: str):
        def hook(_module, args):
            captured[name].append(args[0].detach().cpu())
        return hook

    for name, layer in layers:
        hooks.append(layer.register_forward_pre_hook(make_hook(name)))
    model.eval()
    with torch.no_grad():
        for idx, (images, _labels) in enumerate(loader):
            if idx >= max_batches:
                break
            model(images.to(device))
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(tensors, dim=0) for name, tensors in captured.items() if tensors}


def build_candidates(
    model: nn.Module,
    layer_inputs: dict[str, torch.Tensor],
    bit_options: list[int],
    target_memory_pct: float,
    include_low_rank: bool,
    rank_grid_size: int,
) -> dict[str, list[Candidate]]:
    all_candidates: dict[str, list[Candidate]] = {}
    for name, layer in iter_linear_layers(model):
        weight = layer.weight.detach().cpu()
        dy, dx = weight.shape
        inputs = layer_inputs.get(name)
        if inputs is None:
            continue
        flat_inputs = inputs.reshape(-1, inputs.shape[-1]).float()
        hcol = torch.mean(flat_inputs * flat_inputs, dim=0).clamp_min(1.0e-8)
        hessian_diag = hcol[None, :].expand_as(weight).contiguous()
        layer_score_weight = float(weight.numel())
        min_quant_memory = dy * dx * min(bit_options)
        candidates: list[Candidate] = []

        for bits in bit_options:
            qweight = _symmetric_quantize_per_channel(weight, bits)
            memory = dy * dx * bits
            loss = _local_loss(weight, qweight, hessian_diag)
            candidates.append(
                Candidate(
                    name,
                    "quant",
                    memory,
                    loss,
                    -layer_score_weight * math.log1p(_relative_output_error(layer.cpu(), qweight, inputs)),
                    bits_w=bits,
                )
            )

        if include_low_rank:
            a_full, b_full, _s = _weighted_svd(weight, hessian_diag)
            rmax = min(dx, dy)
            min_rank = max(1, int(math.ceil((target_memory_pct / 100.0) * 32.0 * dy * dx / (max(bit_options) * (dy + dx)))))
            ranks = sorted(
                set(
                    [min_rank, rmax]
                    + [max(min_rank, int(round(x))) for x in torch.linspace(min_rank, rmax, rank_grid_size).tolist()]
                )
            )
            ranks = [r for r in ranks if 1 <= r <= rmax]
            for rank in ranks:
                for bits_a in bit_options:
                    for bits_b in bit_options:
                        memory = rank * (dy * bits_a + dx * bits_b)
                        if memory < min_quant_memory or memory >= dy * dx * 32:
                            continue
                        lr_weight = _low_rank_weight(a_full, b_full, rank, bits_a, bits_b)
                        loss = _local_loss(weight, lr_weight, hessian_diag)
                        candidates.append(
                            Candidate(
                                name,
                                "low_rank_quant",
                                memory,
                                loss,
                                -layer_score_weight * math.log1p(_relative_output_error(layer.cpu(), lr_weight, inputs)),
                                rank=rank,
                                bits_a=bits_a,
                                bits_b=bits_b,
                            )
                        )

        all_candidates[name] = pareto_frontier(candidates)
    return all_candidates


def pareto_frontier(candidates: list[Candidate]) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda c: (c.memory_bits, c.local_loss))
    frontier: list[Candidate] = []
    best_loss = float("inf")
    for cand in ordered:
        if cand.local_loss < best_loss:
            frontier.append(cand)
            best_loss = cand.local_loss
    return frontier


def solve_memory_constrained(candidates: dict[str, list[Candidate]], target_bits: float, bucket_bits: int = 4096) -> dict[str, Candidate]:
    """Multiple-choice knapsack maximizing a negative weighted relative-output-error score."""
    scale = max(bucket_bits, 1)
    budget = int(target_bits // scale)
    names = list(candidates)
    dp: dict[int, tuple[float, list[Candidate]]] = {0: (0.0, [])}
    for name in names:
        new: dict[int, tuple[float, list[Candidate]]] = {}
        for used, (score, chosen) in dp.items():
            for cand in candidates[name]:
                mem = max(1, int(math.ceil(cand.memory_bits / scale)))
                total = used + mem
                if total > budget:
                    continue
                val = score + cand.phi
                if total not in new or val > new[total][0]:
                    new[total] = (val, chosen + [cand])
        if not new:
            raise RuntimeError(f"No feasible candidate set after layer {name}; increase target memory.")
        dp = new
    _, chosen = max(dp.values(), key=lambda item: item[0])
    return {cand.layer: cand for cand in chosen}


def apply_solution(model: nn.Module, solution: dict[str, Candidate], layer_inputs: dict[str, torch.Tensor]) -> nn.Module:
    compressed = copy.deepcopy(model).cpu()
    layers = dict(iter_linear_layers(compressed))
    for name, cand in solution.items():
        layer = layers[name]
        weight = layer.weight.detach().cpu()
        if cand.kind == "quant":
            new_weight = _symmetric_quantize_per_channel(weight, int(cand.bits_w))
        else:
            inputs = layer_inputs[name]
            hcol = torch.mean(inputs.reshape(-1, inputs.shape[-1]).float() ** 2, dim=0).clamp_min(1.0e-8)
            hessian_diag = hcol[None, :].expand_as(weight).contiguous()
            a_full, b_full, _ = _weighted_svd(weight, hessian_diag)
            new_weight = _low_rank_weight(a_full, b_full, int(cand.rank), int(cand.bits_a), int(cand.bits_b))
        layer.weight.data.copy_(new_weight.to(layer.weight.dtype))
    return compressed


def solution_summary(model: nn.Module, solution: dict[str, Candidate]) -> list[LayerSolution]:
    rows = []
    layer_map = dict(iter_linear_layers(model))
    for name, cand in solution.items():
        weight = layer_map[name].weight
        rows.append(
            LayerSolution(
                name=name,
                kind=cand.kind,
                memory_bits=cand.memory_bits,
                original_bits=weight.numel() * 32,
                rank=cand.rank,
                bits_w=cand.bits_w,
                bits_a=cand.bits_a,
                bits_b=cand.bits_b,
            )
        )
    return rows


def save_artifacts(output_dir: str | Path, model: nn.Module, summary: list[LayerSolution], extra: dict) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "compressed_state.pt")
    (out / "compression_summary.json").write_text(
        json.dumps({"layers": [asdict(row) for row in summary], **extra}, indent=2) + "\n"
    )
