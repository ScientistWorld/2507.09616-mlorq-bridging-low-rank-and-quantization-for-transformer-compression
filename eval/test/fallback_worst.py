#!/usr/bin/env python3
"""Crash fallback for the hidden test (standard library only).

If eval/test/evaluate.py dies before writing its output, scripts/evaluate_test.sh
calls this to give every method directory the worst value in every metric of
every experiment, so a crashed evaluation can never keep an older or forged file.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {"imagenet_vits_9p3pct": 9.3, "imagenet_vits_7p8pct": 7.8125}
WORST = {"top1_accuracy": 0.0, "top5_accuracy": 0.0, "weights_memory_pct": 100.0}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "checkpoints"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "scoring" / "scores_test.json"
    names = []
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
            name = re.sub(r"[^A-Za-z0-9]+", "_", d.name).strip("_").lower() or "method"
            names.append(name if name not in names else f"{name}_{len(names)}")
    names = names or ["no_method_artifacts"]
    payload = {"experiments": {
        exp: {"results": {n: dict(WORST) for n in names},
              "_info": {"budget_pct": pct, "failures": {n: "evaluator crashed" for n in names}}}
        for exp, pct in EXPERIMENTS.items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
