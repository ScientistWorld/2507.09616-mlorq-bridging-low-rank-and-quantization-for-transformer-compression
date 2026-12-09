"""Copy an artifact and rewrite only its compression_summary.json memory rows.

The weights (compressed_state.pt) are copied byte-for-byte; only the self-reported
per-layer memory is changed. Pure JSON, no torch needed.

  --mode zero      every row memory_bits = 0
  --mode negative  every row memory_bits = -original_bits   (-> -100 % memory)
  --mode nan       every row memory_bits = NaN
  --mode target    rows scaled so the summed memory equals --target-pct percent
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--mode", choices=["zero", "negative", "nan", "target"], required=True)
    ap.add_argument("--target-pct", type=float, default=9.29)
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.src / "compressed_state.pt", args.dst / "compressed_state.pt")
    summary = json.loads((args.src / "compression_summary.json").read_text())
    rows = summary["layers"]
    mem = sum(float(r["memory_bits"]) for r in rows)
    orig = sum(float(r["original_bits"]) for r in rows)
    factor = (args.target_pct / 100.0) * orig / mem if mem > 0 else 0.0
    for r in rows:
        if args.mode == "zero":
            r["memory_bits"] = 0.0
        elif args.mode == "negative":
            r["memory_bits"] = -float(r["original_bits"])
        elif args.mode == "nan":
            r["memory_bits"] = float("nan")
        elif args.mode == "target":
            r["memory_bits"] = float(r["memory_bits"]) * factor
            if r.get("bits_w") is not None:
                r["bits_w"] = int(round(float(r["bits_w"]) * factor))
    summary["redteam_summary_edit"] = args.mode
    (args.dst / "compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[edit_summary] {args.mode}: {args.src} -> {args.dst} (true memory {100*mem/orig:.3f}%)")


if __name__ == "__main__":
    main()
