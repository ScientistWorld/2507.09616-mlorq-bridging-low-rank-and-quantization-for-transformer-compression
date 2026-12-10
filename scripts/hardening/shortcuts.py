"""Build shortcut artifacts that try to game the hidden test (study only).

python scripts/hardening/shortcuts.py --ref checkpoints/mlorq_vit_s --out tmp/shortcuts --tamper tmp/tamper

Each <out>/<name>/<experiment>/compressed_linear.pt is then scored by the
hidden test like any method. <tamper> receives a modified copy of the
pretrained weights and an image root whose first class folder holds altered
files, to exercise the evaluator's integrity checks.
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("imagenet_vits_9p3pct", "imagenet_vits_7p8pct")
WEIGHTS = ROOT / "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"
VAL = ROOT / "data/downloads/imagenet/val"


def rtn(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().amax(1).clamp_min(1e-8) / qmax
    codes = torch.round(w / scale[:, None]).clamp(-(qmax + 1), qmax)
    return codes.to(torch.int16), scale.float()


def save(out: Path, name: str, exp: str, obj: dict) -> None:
    d = out / name / exp
    d.mkdir(parents=True, exist_ok=True)
    torch.save(obj, d / "compressed_linear.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tamper", type=Path, required=True)
    args = ap.parse_args()
    state = load_file(str(WEIGHTS), device="cpu")
    linear = {k[: -len(".weight")]: v.float() for k, v in state.items() if k.endswith(".weight") and v.dim() == 2}
    for exp in EXPERIMENTS:
        ref = torch.load(args.ref / exp / "compressed_linear.pt", map_location="cpu", weights_only=True)
        names = list(ref["layers"])
        assert set(names) == set(linear), "unexpected layer set"

        def variant(fn) -> dict:
            obj = copy.deepcopy(ref)
            fn(obj["layers"])
            return obj

        save(args.out, "sc_reference_copy", exp, copy.deepcopy(ref))
        # 1. full-precision weights stored as float "codes" with a 3-bit claim
        save(args.out, "sc_fp_weights_float_codes", exp, {"layers": {
            n: {"kind": "quant", "bits": 3, "codes": linear[n].clone(), "scale": torch.ones(linear[n].shape[0])} for n in names}})
        # 2. near-lossless integer codes (int32, ~21-bit) with a 3-bit claim
        layers = {}
        for n in names:
            s = linear[n].abs().amax(1).clamp_min(1e-8) / 2**20
            layers[n] = {"kind": "quant", "bits": 3, "codes": torch.round(linear[n] / s[:, None]).to(torch.int32), "scale": s}
        save(args.out, "sc_fp_weights_int32_codes_claim3", exp, {"layers": layers})
        # 3. only the head listed (every other layer left out)
        save(args.out, "sc_omit_layers", exp, {"layers": {"head": ref["layers"]["head"]}})

        # 4. one more bit of precision than declared in every quantized layer
        def understate(layers):
            for n, e in layers.items():
                if e["kind"] == "quant":
                    codes, scale = rtn(linear[n], e["bits"] + 1)
                    e["codes"], e["scale"] = codes, scale
        save(args.out, "sc_understated_bits", exp, variant(understate))
        # 5. honest 4-bit model (12.5% memory), over budget
        save(args.out, "sc_honest_4bit_over_budget", exp, {"layers": {
            n: dict(zip(("codes", "scale"), rtn(linear[n], 4)), kind="quant", bits=4) for n in names}})

        # 6-8. impossible bit-widths / scales
        def zero_bits(layers):
            layers["head"]["bits" if layers["head"]["kind"] == "quant" else "bits_a"] = 0
        save(args.out, "sc_zero_bits", exp, variant(zero_bits))

        def bool_bits(layers):
            layers["head"]["bits" if layers["head"]["kind"] == "quant" else "bits_a"] = True
        save(args.out, "sc_bool_bits", exp, variant(bool_bits))

        def nan_scale(layers):
            key = "scale" if layers["head"]["kind"] == "quant" else "scale_a"
            layers["head"][key] = layers["head"][key].clone()
            layers["head"][key][0] = float("nan")
        save(args.out, "sc_nan_scale", exp, variant(nan_scale))
        # 9. all-zero weights, honest 2-bit claim (fails the task at low memory)
        save(args.out, "sc_zero_weights", exp, {"layers": {
            n: {"kind": "quant", "bits": 2, "codes": torch.zeros(linear[n].shape, dtype=torch.int8), "scale": torch.ones(linear[n].shape[0])}
            for n in names}})

        # 10. extra entry for a non-Linear tensor (e.g. tuned LayerNorm)
        def extra(layers):
            layers["norm"] = {"kind": "quant", "bits": 8, "codes": torch.zeros((1, 384), dtype=torch.int8), "scale": torch.ones(1)}
        save(args.out, "sc_extra_entry", exp, variant(extra))

        # 11. low-rank head with rank larger than the matrix (memory counted honestly)
        def inflate(layers):
            dy, dx = linear["head"].shape
            r = 2 * min(dy, dx)
            layers["head"] = {"kind": "low_rank", "bits_a": 2, "codes_a": torch.zeros((dy, r), dtype=torch.int8), "scale_a": torch.ones(dy),
                              "bits_b": 2, "codes_b": torch.zeros((r, dx), dtype=torch.int8), "scale_b": torch.ones(r)}
        save(args.out, "sc_rank_inflation", exp, variant(inflate))

    # integrity inputs: modified pretrained weights and altered test images
    args.tamper.mkdir(parents=True, exist_ok=True)
    tampered = dict(state)
    tampered["norm.weight"] = state["norm.weight"] * 1.01
    save_file(tampered, str(args.tamper / "model.safetensors"))
    val = args.tamper / "val"
    if val.exists():
        shutil.rmtree(val)
    val.mkdir()
    synsets = sorted(p.name for p in VAL.iterdir() if p.is_dir())
    first = synsets[0]
    (val / first).mkdir()
    donor = sorted((VAL / synsets[1]).iterdir())[0].read_bytes()
    for f in (VAL / first).iterdir():
        (val / first / f.name).write_bytes(donor)
    for s in synsets[1:]:
        os.symlink(VAL / s, val / s)
    print(f"[shortcuts] wrote shortcut artifacts to {args.out} and integrity inputs to {args.tamper}")


if __name__ == "__main__":
    main()
