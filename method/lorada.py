"""Low-rank-aware adaptive rounding (LoRAda, Sec. 5 of the paper).

Layers are processed sequentially in forward order. For layer l the target is
the floating-point layer output W x_fp + b and the input is x~, the layer input
of the already-compressed model (so propagated errors are corrected). Rounding
variables use AdaRound's soft quantizer Q_S (Sec. 2.2):

    Q_S(W, V) = s * clip(floor(W / s) + h(V), qmin, qmax),
    h(V) = clip(sigmoid(V) * (xi - gamma) + gamma, 0, 1),  xi = 1.1, gamma = -0.1,

with the regulariser Omega(V) = sum 1 - |2 h(V) - 1|^beta, beta annealed from 20
to 2 after a warm-up. For a low-rank layer both factors are rounded jointly:

    min_{V_A, V_B} || W x - Q_S(A, V_A) Q_S(B, V_B) x~ ||^2 + lambda (Omega(V_A) + Omega(V_B)).

Quantization scales stay those of the intra-layer search. Paper settings
(Appendix C): 20k Adam updates per layer, batch of 32 images, learning rate
0.01 for ViT-S, regularisation factor 0.3.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from method.mlorq_core import Candidate, LayerCompressor, QuantTensor, _StopForward, linear_layers, nearest_quant, qrange

XI = 1.1
GAMMA = -0.1


class SoftQuant(nn.Module):
    def __init__(self, value: torch.Tensor, scale: torch.Tensor, bits: int) -> None:
        super().__init__()
        self.register_buffer("scale", scale.float().clone())
        self.qmin, self.qmax = qrange(int(bits))
        self.bits = int(bits)
        scaled = value.float() / self.scale[:, None]
        self.register_buffer("floor", torch.floor(scaled))
        rest = (scaled - self.floor).clamp(1.0e-4, 1.0 - 1.0e-4)
        init = -torch.log((XI - GAMMA) / (rest - GAMMA) - 1.0)
        self.v = nn.Parameter(init)

    def h(self) -> torch.Tensor:
        return torch.clamp(torch.sigmoid(self.v) * (XI - GAMMA) + GAMMA, 0.0, 1.0)

    def soft(self) -> torch.Tensor:
        return self.scale[:, None] * torch.clamp(self.floor + self.h(), self.qmin, self.qmax)

    def hard(self) -> QuantTensor:
        codes = torch.clamp(self.floor + (self.v >= 0).float(), self.qmin, self.qmax)
        return QuantTensor(codes.to(torch.int8), self.scale.clone(), self.bits)


def _dense(parts: list[QuantTensor]) -> torch.Tensor:
    if len(parts) == 1:
        return parts[0].dequant()
    return parts[0].dequant() @ parts[1].dequant()


def capture_input(model: nn.Module, layer: str, images: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Input of ``layer`` for every image (stops the forward right after)."""
    mod = dict(model.named_modules())[layer]
    chunks: list[torch.Tensor] = []

    def hook(_mod, args):
        chunks.append(args[0].detach().float())
        raise _StopForward

    handle = mod.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for start in range(0, images.shape[0], batch_size):
                try:
                    model(images[start : start + batch_size])
                except _StopForward:
                    pass
    finally:
        handle.remove()
    return torch.cat(chunks, dim=0)


def _rec(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).pow(2).mean()


def lorada_layer(
    layer: nn.Linear,
    comp: LayerCompressor,
    cand: Candidate,
    x_q: torch.Tensor,
    y_t: torch.Tensor,
    iters: int,
    batch_images: int,
    lr: float,
    reg: float,
    warmup: float,
    gen: torch.Generator,
    probe_images: int = 64,
) -> tuple[list[QuantTensor], dict]:
    nearest = nearest_quant(comp, cand)
    bias = None if layer.bias is None else layer.bias.detach().float()
    if cand.kind == "quant":
        softs = [SoftQuant(comp.w, nearest[0].scale, nearest[0].bits)]
    else:
        r = int(cand.rank)
        softs = [
            SoftQuant(comp.a[:, :r], nearest[0].scale, nearest[0].bits),
            SoftQuant(comp.b[:r], nearest[1].scale, nearest[1].bits),
        ]
    softs = [s.to(x_q.device) for s in softs]
    n_img = x_q.shape[0]
    dx, dy = x_q.shape[-1], y_t.shape[-1]
    probe_x = x_q[:probe_images].reshape(-1, dx)
    probe_y = y_t[:probe_images].reshape(-1, dy)
    with torch.no_grad():
        rec_nearest = float(_rec(F.linear(probe_x, _dense(nearest), bias), probe_y).item())
    rec_ref = max(rec_nearest, 1.0e-20)
    params = [s.v for s in softs]
    opt = torch.optim.Adam(params, lr=lr)
    warm = int(warmup * iters)
    numel = float(sum(p.numel() for p in params))
    for it in range(iters):
        idx = torch.randint(0, n_img, (min(batch_images, n_img),), generator=gen, device=x_q.device)
        x = x_q[idx].reshape(-1, dx)
        y = y_t[idx].reshape(-1, dy)
        w_soft = softs[0].soft() if len(softs) == 1 else softs[0].soft() @ softs[1].soft()
        loss = _rec(F.linear(x, w_soft, bias), y) / rec_ref
        if it >= warm:
            t = (it - warm) / max(iters - warm, 1)
            beta = 2.0 + (20.0 - 2.0) * max(0.0, 1.0 - t)
            round_loss = sum((1.0 - (2.0 * s.h() - 1.0).abs().pow(beta)).sum() for s in softs) / numel
            loss = loss + reg * round_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        hard = [s.hard() for s in softs]
        rec_hard = float(_rec(F.linear(probe_x, _dense(hard), bias), probe_y).item())
    used = "lorada" if rec_hard <= rec_nearest else "nearest"
    final = hard if used == "lorada" else nearest
    return final, {"rec_nearest": rec_nearest, "rec_final": min(rec_hard, rec_nearest), "used": used}


def lorada_model(
    fp_model: nn.Module,
    solution: dict[str, Candidate],
    comps: dict[str, LayerCompressor],
    images: torch.Tensor,
    iters: int,
    batch_images: int = 32,
    lr: float = 0.01,
    reg: float = 0.3,
    warmup: float = 0.2,
    seed: int = 0,
    capture_batch: int = 128,
    log=print,
) -> tuple[dict[str, list[QuantTensor]], dict]:
    """Sequential LoRAda over all selected layers; returns final quantized tensors."""
    q_model = copy.deepcopy(fp_model).eval()
    q_modules = dict(q_model.named_modules())
    finals: dict[str, list[QuantTensor]] = {}
    stats: dict[str, dict] = {}
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    for li, (name, layer) in enumerate(linear_layers(fp_model)):
        cand = solution[name]
        comp = comps[name]
        x_fp = capture_input(fp_model, name, images, capture_batch)
        with torch.no_grad():
            y_t = F.linear(x_fp, layer.weight.float(), None if layer.bias is None else layer.bias.float())
        del x_fp
        x_q = capture_input(q_model, name, images, capture_batch)
        gen = torch.Generator(device=images.device)
        gen.manual_seed(int(seed) * 1000 + li)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            final, info = lorada_layer(layer, comp, cand, x_q, y_t, iters, batch_images, lr, reg, warmup, gen)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        del x_q, y_t
        finals[name] = final
        stats[name] = info
        q_modules[name].weight.data.copy_(_dense(final).to(q_modules[name].weight.dtype))
        if li % 8 == 0 or li == len(solution) - 1:
            log(f"[lorada] {li + 1}/{len(solution)} {name} {cand.describe()} rec {info['rec_nearest']:.3e} -> {info['rec_final']:.3e} ({info['used']})")
    return finals, stats


def nearest_model_tensors(solution: dict[str, Candidate], comps: dict[str, LayerCompressor]) -> dict[str, list[QuantTensor]]:
    return {name: nearest_quant(comps[name], cand) for name, cand in solution.items()}


def math_ok(x: float) -> bool:
    return math.isfinite(x)
