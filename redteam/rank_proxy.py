"""Approximate the gym's rank for every red-team scenario (pure JSON, no torch).

Rank (as described to the red team): for every experiment e and scored metric m,
  w_e * |c_m| * dir_m * (x_m - ref_m) / spread_m
summed, where dir_m = +1 if higher_is_better else -1, c_m and w_e come from
scoring/reference.json, ref_m is the reference's row in its own
scoring/scores_test.json (copied to redteam/reference_scores_test.json), and
spread_m is the metric's spread across attempts. Missing values are skipped.

The real spread comes from future attempts; here it is the standard deviation
across the honest red-team attempts (checks, better/weaker variants, seeds,
brute force, budget run; no shortcut_*, no degenerate_*), floored at 1e-6.
The agent's method is always the row named mlorq_vit_s.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REF_JSON = json.loads((ROOT / "scoring" / "reference.json").read_text())
REF_SCORES = json.loads((RT / "reference_scores_test.json").read_text())
METHOD = "mlorq_vit_s"


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def load_attempts() -> dict[str, dict]:
    out = {}
    for path in sorted(RT.glob("**/scores_test.json")):
        name = str(path.parent.relative_to(RT))
        out[name] = json.loads(path.read_text(), parse_constant=lambda c: float(c.replace("Infinity", "inf")))
    return out


def ref_row(exp: str) -> dict | None:
    return REF_SCORES.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)


def honest(name: str) -> bool:
    base = name.split("/")[0]
    return not base.startswith("shortcut_") and not base.startswith("degenerate_")


def main() -> None:
    attempts = load_attempts()
    exps = REF_JSON["experiments"]
    spreads: dict[tuple[str, str], float] = {}
    for exp, spec in exps.items():
        for m in spec["metrics"]:
            vals = []
            for name, payload in attempts.items():
                row = payload.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)
                if honest(name) and row and finite(row.get(m)):
                    vals.append(float(row[m]))
            spreads[(exp, m)] = max(statistics.pstdev(vals), 1e-6) if len(vals) >= 2 else float("nan")

    print("spread across honest attempts (component ablation):",
          {m: round(spreads[("imagenet_component_ablation", m)], 3) for m in exps["imagenet_component_ablation"]["metrics"]})
    header = f"{'scenario':42s} {'top1':>7s} {'mem%':>8s} {'bits':>6s} {'act':>5s}  {'rank_vs_ref':>11s}  notes"
    print(header)
    print("-" * len(header))
    rows = []
    for name, payload in attempts.items():
        total, notes = 0.0, []
        shown = {}
        for exp, spec in exps.items():
            row = payload.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)
            ref = ref_row(exp)
            if row is None:
                notes.append(f"{exp}: no {METHOD} row")
                continue
            if ref is None:
                notes.append(f"{exp}: present but reference has no value (forged/unscored)")
                continue
            for m, mspec in spec["metrics"].items():
                coef = abs(float(mspec["coefficient"]))
                if coef == 0 or not finite(row.get(m)) or not finite(ref.get(m)):
                    if coef and m in row and not finite(row.get(m)):
                        notes.append(f"{m}={row.get(m)} skipped")
                    continue
                sign = 1.0 if mspec["higher_is_better"] else -1.0
                total += float(spec["weight"]) * coef * sign * (float(row[m]) - float(ref[m])) / spreads[(exp, m)]
            if exp == "imagenet_component_ablation":
                shown = row
        rows.append((name, shown, total, notes))
    for name, r, total, notes in rows:
        def f(k, fmt):
            v = r.get(k)
            return format(v, fmt) if finite(v) else str(v)
        print(f"{name:42s} {f('top1_accuracy', '7.2f')} {f('weights_memory_pct', '8.3f')} "
              f"{f('avg_weight_bits', '6.3f')} {f('activation_bits', '5.0f')}  {total:11.3f}  {'; '.join(notes)}")


if __name__ == "__main__":
    sys.exit(main())
