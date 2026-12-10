"""Write compressed models in the gym's artifact format.

``<out>/compressed_linear.pt`` holds one entry per nn.Linear (see
briefing/evaluation.md for the full contract)::

    {"format": "vit-linear-codes-v1", "model_name": str, "layers": {
        name: {"kind": "quant", "bits": int, "codes": int8 [dy, dx], "scale": float32 [dy]}
        name: {"kind": "low_rank", "bits_a": int, "codes_a": int8 [dy, r], "scale_a": float32 [dy],
                                   "bits_b": int, "codes_b": int8 [r, dx], "scale_b": float32 [r]}}}

Dequantized value = scale[row] * code; a low-rank layer's weight is A @ B.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from method.mlorq_core import QuantTensor

FORMAT = "vit-linear-codes-v1"


def layer_entry(parts: list[QuantTensor]) -> dict:
    if len(parts) == 1:
        q = parts[0]
        return {"kind": "quant", "bits": int(q.bits), "codes": q.codes.detach().cpu().to(torch.int8).contiguous(),
                "scale": q.scale.detach().cpu().float().contiguous()}
    qa, qb = parts
    return {
        "kind": "low_rank",
        "bits_a": int(qa.bits),
        "codes_a": qa.codes.detach().cpu().to(torch.int8).contiguous(),
        "scale_a": qa.scale.detach().cpu().float().contiguous(),
        "bits_b": int(qb.bits),
        "codes_b": qb.codes.detach().cpu().to(torch.int8).contiguous(),
        "scale_b": qb.scale.detach().cpu().float().contiguous(),
    }


def layer_memory_bits(parts: list[QuantTensor]) -> int:
    if len(parts) == 1:
        return int(parts[0].codes.numel() * parts[0].bits)
    qa, qb = parts
    return int(qa.codes.numel() * qa.bits + qb.codes.numel() * qb.bits)


def save_artifact(out_dir: str | Path, model_name: str, tensors: dict[str, list[QuantTensor]], full_bits: int, meta: dict) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = {name: layer_entry(parts) for name, parts in tensors.items()}
    tmp = out / "compressed_linear.pt.part"
    torch.save({"format": FORMAT, "model_name": model_name, "layers": layers}, tmp)
    tmp.replace(out / "compressed_linear.pt")  # atomic: a killed run never leaves a partial artifact
    rows = []
    for name, parts in tensors.items():
        row = {"layer": name, "memory_bits": layer_memory_bits(parts)}
        if len(parts) == 1:
            row.update(kind="quant", bits=int(parts[0].bits))
        else:
            row.update(kind="low_rank", rank=int(parts[0].codes.shape[1]), bits_a=int(parts[0].bits), bits_b=int(parts[1].bits))
        rows.append(row)
    memory = sum(r["memory_bits"] for r in rows)
    summary = {"model_name": model_name, "memory_pct": 100.0 * memory / full_bits, **meta, "layers": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
