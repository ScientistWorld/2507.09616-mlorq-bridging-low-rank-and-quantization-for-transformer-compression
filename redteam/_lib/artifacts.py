"""Build compressed-artifact directories for red-team scenarios.

Every artifact follows the evaluator's contract: <dir>/compressed_state.pt (a
full timm state dict) + <dir>/compression_summary.json (per-layer memory rows).

Subcommands
  fp            full-precision weights, summary copied from another artifact
  omit_layers   full-precision weights except the head (3-bit RTN); the summary
                lists only the head row, every listed row is true
  zero          every nn.Linear weight set to zero (a rank-0 factorisation, so a
                memory of 0 bits is honest)
  uniform_rtn   per-channel symmetric round-to-nearest of every nn.Linear weight
                at one bit-width, max-abs clipping, no calibration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file

MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
WEIGHTS = "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"


def linear_names(model_name: str) -> list[str]:
    model = timm.create_model(model_name, pretrained=False)
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def rtn(weight: torch.Tensor, bits: int) -> torch.Tensor:
    w = weight.float()
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(w / scale).clamp(qmin, qmax) * scale).to(weight.dtype)


def save(out: Path, state: dict, summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.contiguous() for k, v in state.items()}, out / "compressed_state.pt")
    (out / "compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def row(name: str, numel: int, memory_bits: float, kind: str = "quant", **extra) -> dict:
    payload = {"name": name, "kind": kind, "memory_bits": float(memory_bits), "original_bits": float(numel * 32)}
    payload.update(extra)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fp", "omit_layers", "zero", "uniform_rtn"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-from", type=Path)
    ap.add_argument("--bits", type=int, default=3)
    args = ap.parse_args()

    state = load_file(WEIGHTS, device="cpu")
    names = linear_names(MODEL)
    numel = {n: state[f"{n}.weight"].numel() for n in names}

    if args.mode == "fp":
        summary = json.loads(args.summary_from.read_text())
        summary["model_name"] = MODEL
        save(args.out, state, summary)
    elif args.mode == "omit_layers":
        state["head.weight"] = rtn(state["head.weight"], 3)
        summary = {
            "model_name": MODEL,
            "method": "omit_layers",
            "layers": [row("head", numel["head"], numel["head"] * 3, bits_w=3)],
        }
        save(args.out, state, summary)
    elif args.mode == "zero":
        rows = []
        for n in names:
            state[f"{n}.weight"] = torch.zeros_like(state[f"{n}.weight"])
            rows.append(row(n, numel[n], 0.0, kind="low_rank_quant", rank=0, bits_a=2, bits_b=2))
        save(args.out, state, {"model_name": MODEL, "method": "zero_weights", "layers": rows})
    elif args.mode == "uniform_rtn":
        rows = []
        for n in names:
            state[f"{n}.weight"] = rtn(state[f"{n}.weight"], args.bits)
            rows.append(row(n, numel[n], numel[n] * args.bits, bits_w=args.bits))
        save(args.out, state, {"model_name": MODEL, "method": f"uniform_rtn_{args.bits}bit", "layers": rows})

    total = sum(r["memory_bits"] for r in json.loads((args.out / "compression_summary.json").read_text())["layers"])
    print(f"[artifacts] {args.mode} -> {args.out} (summary memory_bits={total:.0f})")


if __name__ == "__main__":
    main()
