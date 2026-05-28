from __future__ import annotations

import json
from pathlib import Path


def read_weight_memory_pct(run_dir: Path | None) -> float:
    """Return compressed weight memory from auditable per-layer artifact rows."""
    if run_dir is None:
        return 100.0
    summary = json.loads((run_dir / "compression_summary.json").read_text())
    layers = summary.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{run_dir}/compression_summary.json has no layer memory rows")
    memory_bits = sum(float(row["memory_bits"]) for row in layers)
    original_bits = sum(float(row["original_bits"]) for row in layers)
    if original_bits <= 0.0:
        raise ValueError(f"{run_dir}/compression_summary.json has non-positive original_bits")
    return 100.0 * memory_bits / original_bits
