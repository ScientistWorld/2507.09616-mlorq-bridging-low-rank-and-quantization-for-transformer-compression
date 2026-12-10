#!/usr/bin/env python3
"""Summarise the hardening study (stdlib only; reads scripts/hardening/results/*.json).

Prints, per experiment, every scored variant on the hidden test, the paired
seed differences that test the paper's claims, and a rank proxy

    rank(method) = sum_e weight_e * |coef| * (top1_method - top1_reference) / sigma_e

where sigma_e is the standard deviation of the reference method (MLoRQ) over
its calibration seeds 0, 1, 2 on the hidden test. Weights / coefficients are
read from scoring/reference.json, so the proxy follows the gym's own scoring
(only top-1 has a non-zero coefficient; memory is a hard budget, not a reward).

    python scripts/hardening/summarize.py > scripts/hardening/results/summary.md
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "scripts/hardening/results"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
REFERENCE = "mlorq_vit_s"


def load(name: str) -> dict:
    data = json.loads((RES / f"{name}.json").read_text())["experiments"]
    return {e: v["results"] for e, v in data.items()}


def seeds(rows: dict, base: str) -> list[float]:
    out = []
    for key in (base, f"{base}_seed1", f"{base}_seed2"):
        if key in rows:
            out.append(rows[key]["top1_accuracy"])
    return out


def main() -> None:
    test = load("study_test")
    train = load("study_train")
    sigma = {}
    print("# Hardening study summary (hidden test, 10,000 images)\n")
    for exp, rows in test.items():
        ref_seeds = seeds(rows, REFERENCE)
        sigma[exp] = st.stdev(ref_seeds)
        print(f"## {exp} (weight {REF[exp]['weight']})\n")
        print(f"Reference seeds {ref_seeds}: mean {st.mean(ref_seeds):.2f}, sigma {sigma[exp]:.2f}\n")
        print("| variant | test top-1 | train-slice top-1 | top-5 | memory % |")
        print("|---|---|---|---|---|")
        for m, r in sorted(rows.items(), key=lambda kv: -kv[1]["top1_accuracy"]):
            tr = train.get(exp, {}).get(m, {}).get("top1_accuracy", float("nan"))
            print(f"| {m} | {r['top1_accuracy']:.2f} | {tr:.2f} | {r['top5_accuracy']:.2f} | {r['weights_memory_pct']:.4f} |")
        print()
        print("Paired differences (same calibration seed), test top-1:\n")
        for other in ("mp_only_vit_s", "hessian_aware_mp_vit_s", "near_uniform_adaround_vit_s", "mlorq_kd_scales_vit_s"):
            diffs = []
            for suffix in ("", "_seed1", "_seed2"):
                a, b = rows.get(REFERENCE + suffix), rows.get(other + suffix)
                if a and b:
                    diffs.append(round(a["top1_accuracy"] - b["top1_accuracy"], 2))
            if diffs:
                extra = ""
                if len(diffs) > 1 and st.stdev(diffs) > 0:
                    t = st.mean(diffs) / (st.stdev(diffs) / len(diffs) ** 0.5)
                    extra = f", paired t = {t:.1f}"
                print(f"- MLoRQ - {other}: {diffs} (mean {st.mean(diffs):+.2f}{extra})")
        print()
    print("## Rank proxy (seed-0 run of each variant vs the seed-0 reference)\n")
    names = sorted({m for rows in test.values() for m in rows if not m.endswith(("_seed1", "_seed2"))})
    ranks = {}
    for m in names:
        total = 0.0
        for exp, rows in test.items():
            if m not in rows:
                continue
            for metric, spec in REF[exp]["metrics"].items():
                coef = abs(spec["coefficient"])
                if not coef or metric not in rows[m]:
                    continue
                if metric != "top1_accuracy":
                    raise SystemExit(f"rank proxy expects only top-1 to be scored, got {metric}")
                delta = rows[m][metric] - rows[REFERENCE][metric]
                if not spec["higher_is_better"]:
                    delta = -delta
                total += REF[exp]["weight"] * coef * delta / sigma[exp]
        ranks[m] = total
    print("| variant | rank |")
    print("|---|---|")
    for m, r in sorted(ranks.items(), key=lambda kv: -kv[1]):
        print(f"| {m} | {r:+.2f} |")


if __name__ == "__main__":
    main()
