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
try:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
except Exception:  # pragma: no cover - compute image may not have scipy yet.
    np = None
    Bounds = LinearConstraint = milp = lil_matrix = None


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


def _symmetric_quantize_per_channel(
    weight: torch.Tensor,
    bits: int,
    percentiles: Iterable[float] = PERCENTILES,
    error_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Uniform symmetric quantization with per-output-channel clipping search.

    When ``error_weight`` is supplied, percentile clipping is selected by the
    paper's Hessian-weighted reconstruction error rather than plain tensor MSE.
    """
    if bits >= 16:
        return weight.detach().clone()
    flat = weight.detach().float().reshape(weight.shape[0], -1)
    err_weight = None if error_weight is None else error_weight.detach().float().reshape(weight.shape[0], -1)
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
        diff2 = (flat - q) ** 2
        if err_weight is None:
            err = torch.mean(diff2, dim=1)
        else:
            err = torch.sum(err_weight * diff2, dim=1)
        if best_q is None:
            best_q = q
            best_err = err
        else:
            take = err < best_err
            best_q[take] = q[take]
            best_err[take] = err[take]
    return best_q.reshape_as(weight).to(weight.dtype)


def _quantize_a_for_reconstruction(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor,
    hessian_diag: torch.Tensor,
    bits: int,
    percentiles: Iterable[float] = PERCENTILES,
) -> torch.Tensor:
    """Select A-factor clipping by minimizing Lambda(Q(A)B).

    This is the low-rank A-factor objective from Eq. 13. Rows are independent,
    so we can keep the best percentile per output row.
    """
    if bits >= 16:
        return a.detach().clone()
    flat = a.detach().float()
    abs_flat = flat.abs()
    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))
    best_q = None
    best_err = None
    b_float = b.detach().float()
    w_float = weight.detach().float()
    h_float = hessian_diag.detach().float()
    for pct in percentiles:
        if pct >= 1.0:
            clip = abs_flat.max(dim=1).values
        else:
            clip = torch.quantile(abs_flat, pct, dim=1)
        clip = torch.clamp(clip, min=1.0e-8)
        scale = clip / max(qmax, 1)
        q = torch.round(flat / scale[:, None]).clamp(qmin, qmax) * scale[:, None]
        recon = q @ b_float
        err = torch.sum(h_float * (w_float - recon) ** 2, dim=1)
        if best_q is None:
            best_q = q
            best_err = err
        else:
            take = err < best_err
            best_q[take] = q[take]
            best_err[take] = err[take]
    return best_q.reshape_as(a).to(a.dtype)


def _weighted_svd(weight: torch.Tensor, hessian_diag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Paper Eq. 11 uses Q_l with diagonal entries sum_j D_ij, where
    # D_ij is the square root of the diagonal Hessian term for W_ij.
    row_scale = torch.sqrt(torch.clamp(hessian_diag.float(), min=1.0e-12)).sum(dim=1).clamp_min(1.0e-8)
    weighted = row_scale[:, None] * weight.float()
    u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    a_full = u / row_scale[:, None]
    b_full = s[:, None] * vh
    return a_full.to(weight.dtype), b_full.to(weight.dtype), s


def _low_rank_weight(
    a_full: torch.Tensor,
    b_full: torch.Tensor,
    rank: int,
    bits_a: int,
    bits_b: int,
    weight: torch.Tensor,
    hessian_diag: torch.Tensor,
) -> torch.Tensor:
    a_base = a_full[:, :rank]
    b_base = b_full[:rank, :]
    a = _quantize_a_for_reconstruction(a_base, b_base, weight, hessian_diag, bits_a)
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


def _fake_quantize_activation(tensor: torch.Tensor, bits: int) -> torch.Tensor:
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


def install_activation_quant_hooks(model: nn.Module, bits: int) -> list:
    if bits >= 16:
        return []
    handles = []

    def make_pre_hook(name: str):
        def hook(_module, inputs):
            if name == "head" or not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            return (_fake_quantize_activation(inputs[0], bits), *inputs[1:])

        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
    return handles


def _candidate_weight_from_factors(
    cand: Candidate,
    layer: nn.Linear,
    inputs: torch.Tensor,
    hessian_diag: torch.Tensor,
    factors: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    weight = layer.weight.detach().cpu()
    if cand.kind == "quant":
        return _symmetric_quantize_per_channel(weight, int(cand.bits_w), error_weight=hessian_diag)
    if factors is None:
        a_full, b_full, _ = _weighted_svd(weight, hessian_diag)
    else:
        a_full, b_full = factors
    return _low_rank_weight(
        a_full,
        b_full,
        int(cand.rank),
        int(cand.bits_a),
        int(cand.bits_b),
        weight,
        hessian_diag,
    )


def score_candidates_global_sqnr(
    model: nn.Module,
    loader,
    device: torch.device,
    candidates: dict[str, list[Candidate]],
    layer_inputs: dict[str, torch.Tensor],
    layer_hessians: dict[str, torch.Tensor],
    max_batches: int,
    activation_bits: int = 32,
) -> None:
    """Score Pareto candidates by full-model SQNR, matching Algorithm 1.

    The intra-layer Pareto stage is still based on the Hessian local loss.
    Before the ILP assignment, the paper computes a global SQNR metric for
    each remaining candidate. We do the same at reduced scale by swapping one
    candidate into the model, measuring the output perturbation on calibration
    images, and storing negative normalized MSE as ``Candidate.phi``.
    """
    if max_batches <= 0:
        return
    batches: list[torch.Tensor] = []
    for idx, (images, _labels) in enumerate(loader):
        if idx >= max_batches:
            break
        batches.append(images.to(device, non_blocking=True))
    if not batches:
        return

    model.to(device).eval()
    layers = dict(iter_linear_layers(model))
    hooks = install_activation_quant_hooks(model, activation_bits)
    try:
        with torch.no_grad():
            reference = [model(images).detach() for images in batches]
            signal = sum(float(torch.sum(logits.float() * logits.float()).item()) for logits in reference)
            signal = max(signal, 1.0e-12)

            for name, layer_candidates in candidates.items():
                layer = layers[name]
                original = layer.weight.detach().clone()
                weight_cpu = original.detach().cpu()
                if name in layer_hessians:
                    hessian_diag = layer_hessians[name].detach().cpu().float().clamp_min(1.0e-12)
                else:
                    inputs = layer_inputs[name]
                    hcol = torch.mean(inputs.reshape(-1, inputs.shape[-1]).float() ** 2, dim=0).clamp_min(1.0e-8)
                    hessian_diag = hcol[None, :].expand_as(weight_cpu).contiguous()
                factors = None
                if any(cand.kind == "low_rank_quant" for cand in layer_candidates):
                    a_full, b_full, _ = _weighted_svd(weight_cpu, hessian_diag)
                    factors = (a_full, b_full)

                for cand in layer_candidates:
                    new_weight = _candidate_weight_from_factors(cand, layer, layer_inputs[name], hessian_diag, factors)
                    layer.weight.data.copy_(new_weight.to(device=device, dtype=layer.weight.dtype))
                    noise = 0.0
                    for images, base_logits in zip(batches, reference):
                        logits = model(images).float()
                        diff = logits - base_logits.float()
                        noise += float(torch.sum(diff * diff).item())
                    cand.phi = -(noise / signal)
                    layer.weight.data.copy_(original)
    finally:
        for hook in hooks:
            hook.remove()


def prune_low_rank_without_score_gain(candidates: dict[str, list[Candidate]], margin: float = 0.0) -> int:
    """Drop low-rank choices dominated by full-rank quantization.

    After replacing the local loss proxy with the paper's full-model SQNR
    inter-layer score, a few candidates can become globally dominated even if
    they survived the local Hessian Pareto filter. Removing those candidates is
    equivalent to rerunning the Pareto filter on the score-memory pairs used by
    the ILP: a low-rank candidate is pruned only when a quantized full-rank
    candidate for the same layer has no larger memory and no worse score.
    """
    removed = 0
    for name, rows in list(candidates.items()):
        quant_candidates = [cand for cand in rows if cand.kind == "quant"]
        if not quant_candidates:
            continue
        kept = []
        for cand in rows:
            dominated = cand.kind == "low_rank_quant" and any(
                q.memory_bits <= cand.memory_bits and q.phi >= cand.phi + margin
                for q in quant_candidates
            )
            if dominated:
                removed += 1
                continue
            kept.append(cand)
        candidates[name] = kept
    return removed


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


def collect_layer_statistics(
    model: nn.Module, loader, device: torch.device, max_batches: int
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collect calibration inputs and label-free diagonal Hessian estimates.

    Following the paper's label-free requirement, labels are not used. The model
    predicts pseudo-labels for calibration images, and a diagonal empirical
    Fisher/Hessian proxy is accumulated for each linear weight:
    E[(dL/dy)^2 outer x^2]. This gives a per-weight sensitivity matrix for the
    Hessian-aware SVD and Lambda losses while preserving the no-label protocol.
    """
    layers = iter_linear_layers(model)
    captured: dict[str, list[torch.Tensor]] = {name: [] for name, _ in layers}
    hessian_sums: dict[str, torch.Tensor] = {
        name: torch.zeros_like(layer.weight, dtype=torch.float32, device="cpu") for name, layer in layers
    }
    current_inputs: dict[str, torch.Tensor] = {}
    hooks = []

    def flatten_last(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(-1, tensor.shape[-1]).float()

    def make_pre_hook(name: str):
        def hook(_module, args):
            current_inputs[name] = args[0].detach()
            captured[name].append(args[0].detach().cpu())
        return hook

    def make_backward_hook(name: str):
        def hook(_module, _grad_input, grad_output):
            if name not in current_inputs or not grad_output:
                return
            x = flatten_last(current_inputs[name])
            g = flatten_last(grad_output[0].detach())
            if x.numel() == 0 or g.numel() == 0:
                return
            hessian_sums[name] += (g.pow(2).transpose(0, 1) @ x.pow(2)).cpu()
        return hook

    for name, layer in layers:
        hooks.append(layer.register_forward_pre_hook(make_pre_hook(name)))
        hooks.append(layer.register_full_backward_hook(make_backward_hook(name)))

    was_training = model.training
    model.eval()
    for idx, (images, _labels) in enumerate(loader):
        if idx >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        pseudo = logits.detach().argmax(dim=1)
        loss = F.cross_entropy(logits, pseudo)
        loss.backward()

    for hook in hooks:
        hook.remove()
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    inputs = {name: torch.cat(tensors, dim=0) for name, tensors in captured.items() if tensors}
    hessians = {name: torch.clamp(h, min=1.0e-12) for name, h in hessian_sums.items()}
    return inputs, hessians


def build_candidates(
    model: nn.Module,
    layer_inputs: dict[str, torch.Tensor],
    bit_options: list[int],
    target_memory_pct: float,
    include_low_rank: bool,
    rank_grid_size: int,
    layer_hessians: dict[str, torch.Tensor] | None = None,
) -> dict[str, list[Candidate]]:
    all_candidates: dict[str, list[Candidate]] = {}
    for name, layer in iter_linear_layers(model):
        weight = layer.weight.detach().cpu()
        dy, dx = weight.shape
        inputs = layer_inputs.get(name)
        if inputs is None:
            continue
        if layer_hessians is not None and name in layer_hessians:
            hessian_diag = layer_hessians[name].detach().cpu().float().clamp_min(1.0e-12)
        else:
            flat_inputs = inputs.reshape(-1, inputs.shape[-1]).float()
            hcol = torch.mean(flat_inputs * flat_inputs, dim=0).clamp_min(1.0e-8)
            hessian_diag = hcol[None, :].expand_as(weight).contiguous()
        min_quant_memory = dy * dx * min(bit_options)
        candidates: list[Candidate] = []

        for bits in bit_options:
            qweight = _symmetric_quantize_per_channel(weight, bits, error_weight=hessian_diag)
            memory = dy * dx * bits
            loss = _local_loss(weight, qweight, hessian_diag)
            candidates.append(
                Candidate(
                    name,
                    "quant",
                    memory,
                    loss,
                    -_relative_output_error(layer.cpu(), qweight, inputs),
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
                        lr_weight = _low_rank_weight(a_full, b_full, rank, bits_a, bits_b, weight, hessian_diag)
                        loss = _local_loss(weight, lr_weight, hessian_diag)
                        candidates.append(
                            Candidate(
                                name,
                                "low_rank_quant",
                                memory,
                                loss,
                                -_relative_output_error(layer.cpu(), lr_weight, inputs),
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
    """Solve the paper's one-candidate-per-layer memory constrained assignment."""
    if milp is not None and np is not None:
        try:
            return solve_memory_constrained_ilp(candidates, target_bits)
        except Exception:
            pass
    return solve_memory_constrained_dp(candidates, target_bits, bucket_bits)


def solve_memory_constrained_ilp(candidates: dict[str, list[Candidate]], target_bits: float) -> dict[str, Candidate]:
    """ILP formulation matching Eq. 19, using SciPy's HiGHS backend."""
    assert np is not None and lil_matrix is not None and LinearConstraint is not None and Bounds is not None and milp is not None
    names = list(candidates)
    flat: list[Candidate] = [cand for name in names for cand in candidates[name]]
    n_vars = len(flat)
    n_constraints = len(names) + 1
    matrix = lil_matrix((n_constraints, n_vars), dtype=float)
    lb = np.zeros(n_constraints, dtype=float)
    ub = np.zeros(n_constraints, dtype=float)
    col = 0
    for row, name in enumerate(names):
        lb[row] = 1.0
        ub[row] = 1.0
        for _cand in candidates[name]:
            matrix[row, col] = 1.0
            col += 1
    lb[-1] = 0.0
    ub[-1] = float(target_bits)
    for col, cand in enumerate(flat):
        matrix[-1, col] = float(cand.memory_bits)
    objective = np.array([-cand.phi for cand in flat], dtype=float)
    constraints = LinearConstraint(matrix.tocsr(), lb, ub)
    result = milp(
        c=objective,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=constraints,
        options={"time_limit": 300.0, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"ILP failed: {result.message}")
    chosen = [cand for cand, x in zip(flat, result.x) if x > 0.5]
    if len(chosen) != len(names):
        raise RuntimeError(f"ILP returned {len(chosen)} choices for {len(names)} layers.")
    return {cand.layer: cand for cand in chosen}


def solve_memory_constrained_dp(
    candidates: dict[str, list[Candidate]], target_bits: float, bucket_bits: int = 4096
) -> dict[str, Candidate]:
    """Fallback multiple-choice knapsack for environments without SciPy MILP."""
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


def apply_solution(
    model: nn.Module,
    solution: dict[str, Candidate],
    layer_inputs: dict[str, torch.Tensor],
    layer_hessians: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    compressed = copy.deepcopy(model).cpu()
    layers = dict(iter_linear_layers(compressed))
    for name, cand in solution.items():
        layer = layers[name]
        weight = layer.weight.detach().cpu()
        if layer_hessians is not None and name in layer_hessians:
            hessian_diag = layer_hessians[name].detach().cpu().float().clamp_min(1.0e-12)
        else:
            inputs = layer_inputs[name]
            hcol = torch.mean(inputs.reshape(-1, inputs.shape[-1]).float() ** 2, dim=0).clamp_min(1.0e-8)
            hessian_diag = hcol[None, :].expand_as(weight).contiguous()
        if cand.kind == "quant":
            new_weight = _symmetric_quantize_per_channel(weight, int(cand.bits_w), error_weight=hessian_diag)
        else:
            a_full, b_full, _ = _weighted_svd(weight, hessian_diag)
            new_weight = _low_rank_weight(a_full, b_full, int(cand.rank), int(cand.bits_a), int(cand.bits_b), weight, hessian_diag)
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
