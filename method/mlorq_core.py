"""MLoRQ: Mixed Low-Rank and Quantization (Gordon et al., 2025) - core algorithm.

Implements, for every nn.Linear of a pretrained transformer:

* Label-Free Hessian (EPTQ [14]): diagonal Gauss-Newton Hessian of the model
  output w.r.t. each weight, estimated with random output projections
  (100 iterations on a 32-image representative batch, Appendix C).
* Intra-layer search (Sec. 4.1): Hessian-aware SVD (Eq. 10-11), quantization
  parameter search for W (Hessian-MSE, Eq. 17), A (Eq. 13) and B (Eq. 14) on
  the paper's percentile grid, local loss Lambda (Eq. 9), memory M (Eq. 15)
  and the Pareto frontier over all rank / bit-width options.
* Inter-layer search (Sec. 4.2): full-model SQNR of every Pareto candidate
  (Eq. 16, minimised as normalised MSE, Eq. 18) with the paper's linear
  interpolation for many low-rank candidates (Appendix E, Eq. 21), followed
  by the memory-constrained integer linear program (Eq. 19).

Low-rank-aware adaptive rounding (LoRAda, Sec. 5) lives in ``lorada.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PERCENTILES = (0.97, 0.98, 0.99, 0.995, 0.9995, 0.9997, 0.9999, 0.99995, 0.99999, 1.0)
BIT_OPTIONS = (2, 3, 4, 6, 8)


def linear_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]


def qrange(bits: int) -> tuple[int, int]:
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


@dataclass
class QuantTensor:
    """Per-row symmetric uniform quantization: value = scale[row] * code."""

    codes: torch.Tensor  # int8, same shape as the quantized tensor
    scale: torch.Tensor  # float32, one per row
    bits: int

    def dequant(self) -> torch.Tensor:
        return self.codes.float() * self.scale[:, None]


def quantize_rows(
    tensor: torch.Tensor,
    bits: int,
    row_error: Callable[[torch.Tensor], torch.Tensor],
    percentiles: tuple[float, ...] = PERCENTILES,
) -> QuantTensor:
    """Line search over per-row clipping percentiles (Appendix C).

    ``row_error(dequantized)`` returns one error value per row; each row keeps
    the percentile with the smallest error.
    """
    t = tensor.float()
    qmin, qmax = qrange(bits)
    abs_t = t.abs()
    best_codes = best_scale = best_err = None
    for pct in percentiles:
        clip = abs_t.amax(dim=1) if pct >= 1.0 else torch.quantile(abs_t, pct, dim=1)
        scale = clip.clamp_min(1.0e-8) / qmax
        codes = torch.round(t / scale[:, None]).clamp_(qmin, qmax)
        err = row_error(codes * scale[:, None])
        if best_err is None:
            best_codes, best_scale, best_err = codes, scale, err
        else:
            take = err < best_err
            best_codes = torch.where(take[:, None], codes, best_codes)
            best_scale = torch.where(take, scale, best_scale)
            best_err = torch.where(take, err, best_err)
    return QuantTensor(best_codes.to(torch.int8), best_scale.float().contiguous(), int(bits))


# --------------------------------------------------------------------------
# Label-Free Hessian
# --------------------------------------------------------------------------


def label_free_hessian(model: nn.Module, images: torch.Tensor, iterations: int, seed: int) -> dict[str, torch.Tensor]:
    """Diagonal weight Hessian of the network output, label free (EPTQ [14]).

    For random output directions v ~ N(0, I), E_v[(dv^T f / dW)^2] equals the
    diagonal of the Gauss-Newton matrix J_W^T J_W. Per-image weight gradients
    are formed from the captured layer inputs and output gradients, squared,
    and averaged over images and iterations.
    """
    model.eval()
    layers = linear_layers(model)
    requires = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    hess = {name: torch.zeros(mod.weight.shape, dtype=torch.float32, device=images.device) for name, mod in layers}
    inputs: dict[str, torch.Tensor] = {}
    handles = []

    def forward_hook(name: str):
        def hook(_mod, inp, out):
            inputs[name] = inp[0].detach().float()

            def grad_hook(grad):
                x = inputs[name]
                g = grad.float()
                if x.dim() == 3:
                    per_image = torch.bmm(g.transpose(1, 2), x)  # (B, dy, dx)
                    hess[name].add_(per_image.pow(2).sum(dim=0))
                else:
                    hess[name].add_(g.pow(2).t() @ x.pow(2))

            out.register_hook(grad_hook)

        return hook

    for name, mod in layers:
        handles.append(mod.register_forward_hook(forward_hook(name)))
    batch = images.detach().clone().requires_grad_(True)
    logits = model(batch)
    for handle in handles:
        handle.remove()
    gen = torch.Generator(device=images.device)
    gen.manual_seed(int(seed))
    for _ in range(int(iterations)):
        v = torch.randn(logits.shape, generator=gen, device=logits.device, dtype=logits.dtype)
        logits.backward(v, retain_graph=True)
    del logits, batch
    inputs.clear()
    for p, flag in zip(model.parameters(), requires):
        p.requires_grad_(flag)
    norm = 1.0 / float(iterations * images.shape[0])
    return {name: (h * norm).clamp_min(1.0e-30) for name, h in hess.items()}


# --------------------------------------------------------------------------
# Intra-layer search
# --------------------------------------------------------------------------


def hessian_svd(weight: torch.Tensor, hess: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. 10-11: SVD of Q W with Q_ii = sum_j D_ij, D = sqrt(diag H).

    Returns A = Q^-1 U and B = Sigma V^T (full rank); rank r keeps A[:, :r], B[:r].
    """
    d = hess.float().clamp_min(1.0e-30).sqrt()
    q = d.sum(dim=1).clamp_min(1.0e-12)
    u, s, vh = torch.linalg.svd(q[:, None] * weight.float(), full_matrices=False)
    return (u / q[:, None]).contiguous(), (s[:, None] * vh).contiguous()


@dataclass
class Candidate:
    layer: str
    kind: str  # "quant" | "low_rank"
    memory_bits: int
    local_loss: float
    bits: int | None = None
    rank: int | None = None
    bits_a: int | None = None
    bits_b: int | None = None
    phi: float | None = None  # global inter-layer metric, lower is better

    @property
    def key(self) -> tuple:
        return (self.kind, self.bits, self.rank, self.bits_a, self.bits_b)

    def describe(self) -> str:
        if self.kind == "quant":
            return f"Q{self.bits}"
        return f"LR r={self.rank} A{self.bits_a}/B{self.bits_b}"


class LayerCompressor:
    """All compressed representations of one linear layer (Sec. 4.1)."""

    def __init__(
        self,
        name: str,
        weight: torch.Tensor,
        hess: torch.Tensor,
        bit_options: tuple[int, ...],
        include_low_rank: bool,
        rank_grid: int,
    ) -> None:
        self.name = name
        self.w = weight.detach().float().contiguous()
        self.h = hess.detach().float().contiguous()
        self.dy, self.dx = self.w.shape
        self.bit_options = tuple(bit_options)
        w, h = self.w, self.h
        # Eq. 17: Hessian-MSE quantization parameters for the full-rank weight.
        self.quant = {b: quantize_rows(w, b, lambda q: (h * (w - q) ** 2).sum(dim=1)) for b in self.bit_options}
        self.has_low_rank = include_low_rank
        self.ranks: list[int] = []
        if include_low_rank:
            a, bmat = hessian_svd(w, h)
            self.a, self.b = a, bmat
            # Eq. 13: A's per-row parameters minimise Lambda(Q(A) B) on the full SVD.
            self.qa = {b: quantize_rows(a, b, lambda qa: (h * (w - qa @ bmat) ** 2).sum(dim=1)) for b in self.bit_options}
            # Eq. 14: B's per-row parameters minimise ||B - Q(B)||^2.
            self.qb = {b: quantize_rows(bmat, b, lambda qb: ((bmat - qb) ** 2).sum(dim=1)) for b in self.bit_options}
            rmax = min(self.dy, self.dx)
            grid = {max(1, int(round(rmax * (i + 1) / rank_grid))) for i in range(rank_grid)}
            self.ranks = sorted(r for r in grid if 1 <= r <= rmax)

    # -- weights -----------------------------------------------------------
    def local_loss(self, compressed: torch.Tensor) -> float:
        return float((self.h * (self.w - compressed) ** 2).sum().item())

    def candidate_weight(self, cand: Candidate) -> torch.Tensor:
        if cand.kind == "quant":
            return self.quant[int(cand.bits)].dequant()
        a = self.qa[int(cand.bits_a)].dequant()[:, : cand.rank]
        b = self.qb[int(cand.bits_b)].dequant()[: cand.rank]
        return a @ b

    # -- candidate enumeration -------------------------------------------
    def enumerate(self, include_low_rank: bool) -> list[Candidate]:
        cands = []
        for b in self.bit_options:
            cands.append(
                Candidate(self.name, "quant", int(self.dy * self.dx * b), self.local_loss(self.quant[b].dequant()), bits=int(b))
            )
        if include_low_rank and self.has_low_rank:
            max_mem = self.dy * self.dx * max(self.bit_options)
            for ba in self.bit_options:
                qa = self.qa[ba].dequant()
                for bb in self.bit_options:
                    qb = self.qb[bb].dequant()
                    acc = torch.zeros_like(self.w)
                    prev = 0
                    for r in self.ranks:
                        acc = acc + qa[:, prev:r] @ qb[prev:r]
                        prev = r
                        memory = int(r * (self.dy * ba + self.dx * bb))
                        if memory >= max_mem:
                            continue
                        cands.append(
                            Candidate(self.name, "low_rank", memory, self.local_loss(acc), rank=int(r), bits_a=int(ba), bits_b=int(bb))
                        )
        return cands


def pareto_frontier(cands: list[Candidate]) -> list[Candidate]:
    """Sec. 4.1.3: keep options not dominated in (memory, local loss)."""
    ordered = sorted(cands, key=lambda c: (c.memory_bits, c.local_loss))
    frontier: list[Candidate] = []
    best = float("inf")
    for cand in ordered:
        if cand.local_loss < best:
            frontier.append(cand)
            best = cand.local_loss
    return frontier


# --------------------------------------------------------------------------
# Inter-layer search: full-model SQNR
# --------------------------------------------------------------------------


class _StopForward(Exception):
    pass


class SqnrScorer:
    """Normalised output MSE (1 / SQNR, Eq. 18) with one layer compressed.

    The rest of the model stays in floating point. Inputs of every transformer
    block are cached so a perturbed layer only re-runs the blocks after it.
    Assumes a timm VisionTransformer (blocks / norm / forward_head).
    """

    def __init__(self, model: nn.Module, images: torch.Tensor, batch_size: int = 128) -> None:
        self.model = model.eval()
        self.batch_size = batch_size
        self.blocks = list(model.blocks)
        self.cache: list[list[torch.Tensor]] = [[] for _ in range(len(self.blocks) + 1)]
        handles = []

        def pre_hook(idx: int):
            def hook(_mod, args):
                self.cache[idx].append(args[0].detach())

            return hook

        for idx, blk in enumerate(self.blocks):
            handles.append(blk.register_forward_pre_hook(pre_hook(idx)))
        handles.append(model.norm.register_forward_pre_hook(pre_hook(len(self.blocks))))
        logits = []
        with torch.no_grad():
            for start in range(0, images.shape[0], batch_size):
                logits.append(model(images[start : start + batch_size]).float())
        for handle in handles:
            handle.remove()
        self.base = logits
        self.signal = float(sum(float((x * x).sum().item()) for x in logits))
        self.modules = dict(model.named_modules())
        # sanity: re-running from a cached input reproduces the base logits
        check = self._logits_from(0)
        err = max(float((a - b).abs().max().item()) for a, b in zip(check, self.base))
        assert err < 1.0e-3, f"block-cache replay mismatch {err}"

    def _start_index(self, layer: str) -> int:
        parts = layer.split(".")
        if parts[0] == "blocks":
            return int(parts[1])
        return len(self.blocks)

    @torch.no_grad()
    def _logits_from(self, start: int) -> list[torch.Tensor]:
        out = []
        for chunk in self.cache[start]:
            x = chunk
            for blk in self.blocks[start:]:
                x = blk(x)
            x = self.model.norm(x)
            out.append(self.model.forward_head(x).float())
        return out

    @torch.no_grad()
    def phi(self, layer: str, weight: torch.Tensor) -> float:
        mod = self.modules[layer]
        original = mod.weight.data.clone()
        mod.weight.data.copy_(weight.to(mod.weight.dtype))
        try:
            logits = self._logits_from(self._start_index(layer))
        finally:
            mod.weight.data.copy_(original)
        noise = sum(float(((a - b) ** 2).sum().item()) for a, b in zip(logits, self.base))
        return noise / max(self.signal, 1.0e-30)


def score_candidates_sqnr(
    scorer: SqnrScorer,
    comps: dict[str, LayerCompressor],
    cands: dict[str, list[Candidate]],
    k_inf: int,
) -> int:
    """Set ``phi`` = 1/SQNR on every candidate (Sec. 4.2, Appendix E).

    Quantization-only candidates are always measured. Low-rank candidates are
    grouped by (b_A, b_B); groups larger than ``k_inf`` are measured at
    ``k_inf`` memory-spread points and linearly interpolated in Lambda for
    the rest (Eq. 21). Returns the number of full-model evaluations.
    """
    evaluations = 0
    for name, rows in cands.items():
        comp = comps[name]
        measured: dict[tuple, float] = {}

        def measure(c: Candidate) -> float:
            nonlocal evaluations
            if c.key not in measured:
                measured[c.key] = scorer.phi(name, comp.candidate_weight(c))
                evaluations += 1
            return measured[c.key]

        groups: dict[tuple[int, int], list[Candidate]] = {}
        for c in rows:
            if c.phi is not None:
                continue  # already scored (candidate shared with another Pareto set)
            if c.kind == "quant":
                c.phi = measure(c)
            else:
                groups.setdefault((int(c.bits_a), int(c.bits_b)), []).append(c)
        for group in groups.values():
            group.sort(key=lambda c: c.memory_bits)
            if len(group) <= k_inf:
                for c in group:
                    c.phi = measure(c)
                continue
            lo, hi = group[0].memory_bits, group[-1].memory_bits
            anchors: list[Candidate] = []
            for i in range(k_inf):
                target = lo + (hi - lo) * i / max(k_inf - 1, 1)
                best = min(group, key=lambda c: abs(c.memory_bits - target))
                if best not in anchors:
                    anchors.append(best)
            anchors.sort(key=lambda c: c.memory_bits)
            for c in anchors:
                c.phi = measure(c)
            for c in group:
                if c in anchors:
                    continue
                low = max((a for a in anchors if a.memory_bits <= c.memory_bits), key=lambda a: a.memory_bits, default=anchors[0])
                high = min((a for a in anchors if a.memory_bits >= c.memory_bits), key=lambda a: a.memory_bits, default=anchors[-1])
                if low is high or high.local_loss == low.local_loss:
                    c.phi = low.phi
                    continue
                beta = (c.local_loss - low.local_loss) / (high.local_loss - low.local_loss)
                c.phi = (1.0 - beta) * float(low.phi) + beta * float(high.phi)
    return evaluations


def score_candidates_hawq(comps: dict[str, LayerCompressor], cands: dict[str, list[Candidate]]) -> None:
    """Hessian-aware MP [9] (HAWQ-v2) global metric: Tr(H)/n * ||W - W~||^2."""
    for name, rows in cands.items():
        comp = comps[name]
        mean_trace = float(comp.h.mean().item())
        for c in rows:
            diff = comp.w - comp.candidate_weight(c)
            c.phi = mean_trace * float((diff * diff).sum().item())


# --------------------------------------------------------------------------
# Integer linear program (Eq. 19)
# --------------------------------------------------------------------------


def solve_ilp(cands: dict[str, list[Candidate]], budget_bits: float) -> dict[str, Candidate]:
    """min sum phi s.t. one candidate per layer and total memory <= budget."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    names = list(cands)
    min_total = sum(min(c.memory_bits for c in cands[n]) for n in names)
    if min_total > budget_bits:
        raise RuntimeError(f"infeasible budget: cheapest assignment needs {min_total} bits > {budget_bits}")
    flat = [c for n in names for c in cands[n]]
    phis = np.array([float(c.phi) for c in flat], dtype=float)
    scale = 1.0 / max(float(np.abs(phis).max()), 1.0e-30)
    eq = lil_matrix((len(names), len(flat)), dtype=float)
    col = 0
    for row, name in enumerate(names):
        for _ in cands[name]:
            eq[row, col] = 1.0
            col += 1
    mem = np.array([[float(c.memory_bits) for c in flat]])
    result = milp(
        c=phis * scale,
        integrality=np.ones(len(flat), dtype=int),
        bounds=Bounds(np.zeros(len(flat)), np.ones(len(flat))),
        constraints=[LinearConstraint(eq.tocsr(), 1.0, 1.0), LinearConstraint(mem, -np.inf, float(budget_bits))],
        options={"mip_rel_gap": 0.0},
    )
    if result.x is None or not result.success:
        raise RuntimeError(f"ILP failed: {result.message}")
    chosen = {c.layer: c for c, x in zip(flat, result.x) if x > 0.5}
    if len(chosen) != len(names):
        raise RuntimeError("ILP did not select exactly one candidate per layer")
    assert sum(c.memory_bits for c in chosen.values()) <= budget_bits
    return chosen


def total_memory_bits(solution: dict[str, Candidate]) -> int:
    return int(sum(c.memory_bits for c in solution.values()))


def full_memory_bits(model: nn.Module) -> int:
    return int(sum(mod.weight.numel() * 32 for _, mod in linear_layers(model)))


def describe_solution(solution: dict[str, Candidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in solution.values():
        key = "low_rank" if c.kind == "low_rank" else f"{c.bits}bit"
        counts[key] = counts.get(key, 0) + 1
    return counts


def nearest_quant(comp: LayerCompressor, cand: Candidate) -> list[QuantTensor]:
    """The nearest-rounded quantized tensors of a selected candidate."""
    if cand.kind == "quant":
        return [comp.quant[int(cand.bits)]]
    qa = comp.qa[int(cand.bits_a)]
    qb = comp.qb[int(cand.bits_b)]
    r = int(cand.rank)
    return [
        QuantTensor(qa.codes[:, :r].contiguous(), qa.scale.clone(), qa.bits),
        QuantTensor(qb.codes[:r].contiguous(), qb.scale[:r].clone(), qb.bits),
    ]


def rtn_mse_quant(weight: torch.Tensor, bits: int) -> QuantTensor:
    """Plain per-row MSE-clipped round-to-nearest (no Hessian, no data)."""
    w = weight.float()
    return quantize_rows(w, bits, lambda q: ((w - q) ** 2).sum(dim=1))


def near_uniform_allocation(model: nn.Module, budget_bits: float, base_bits: int = 3, low_bits: int = 2) -> dict[str, int]:
    """Fixed rule: every layer at ``base_bits``; demote the largest layers to
    ``low_bits`` (in model order among equal sizes) until the budget holds."""
    layers = linear_layers(model)
    bits = {name: base_bits for name, _ in layers}
    numel = {name: mod.weight.numel() for name, mod in layers}
    order = sorted(range(len(layers)), key=lambda i: (-numel[layers[i][0]], i))
    for i in order:
        if sum(numel[n] * b for n, b in bits.items()) <= budget_bits:
            break
        bits[layers[i][0]] = low_bits
    if sum(numel[n] * b for n, b in bits.items()) > budget_bits:
        raise RuntimeError("near-uniform allocation cannot meet the budget")
    return bits


def math_isfinite(x: float) -> bool:
    return math.isfinite(float(x))
