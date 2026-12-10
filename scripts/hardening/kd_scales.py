"""Study variant (not part of the reference method): distil per-row scales.

Starting from finished artifacts, every integer code and bit-width stays
fixed; only the per-row quantization scales (one float per row, part of any
uniform quantizer) are tuned so the compressed model's logits match the
full-precision model's on the unlabeled calibration pool (KL divergence).
The output is an ordinary artifact with the same memory as its source.

python scripts/hardening/kd_scales.py --pair SRC_DIR=DST_DIR [--pair ...] --device cuda:0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.calibration import load_images, select_paths  # noqa: E402

MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
WEIGHTS = ROOT / "data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"


class CodedLinear(nn.Module):
    def __init__(self, entry: dict, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.kind = entry["kind"]
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        if self.kind == "quant":
            self.register_buffer("codes", entry["codes"].float())
            self.register_buffer("scale", entry["scale"].float())
            self.theta = nn.Parameter(torch.zeros_like(self.scale))
        else:
            self.register_buffer("codes_a", entry["codes_a"].float())
            self.register_buffer("scale_a", entry["scale_a"].float())
            self.register_buffer("codes_b", entry["codes_b"].float())
            self.register_buffer("scale_b", entry["scale_b"].float())
            self.theta_a = nn.Parameter(torch.zeros_like(self.scale_a))
            self.theta_b = nn.Parameter(torch.zeros_like(self.scale_b))

    def weight(self) -> torch.Tensor:
        if self.kind == "quant":
            return (self.scale * self.theta.exp())[:, None] * self.codes
        a = (self.scale_a * self.theta_a.exp())[:, None] * self.codes_a
        b = (self.scale_b * self.theta_b.exp())[:, None] * self.codes_b
        return a @ b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight(), self.bias)

    def tuned_entry(self, entry: dict) -> dict:
        out = dict(entry)
        with torch.no_grad():
            if self.kind == "quant":
                out["scale"] = (self.scale * self.theta.exp()).cpu().float().contiguous()
            else:
                out["scale_a"] = (self.scale_a * self.theta_a.exp()).cpu().float().contiguous()
                out["scale_b"] = (self.scale_b * self.theta_b.exp()).cpu().float().contiguous()
        return out


def build_student(base: nn.Module, layers: dict) -> tuple[nn.Module, dict[str, CodedLinear]]:
    student = copy.deepcopy(base)
    coded = {}
    for name, mod in list(student.named_modules()):
        if isinstance(mod, nn.Linear):
            parent_name, _, attr = name.rpartition(".")
            parent = student.get_submodule(parent_name) if parent_name else student
            cl = CodedLinear(layers[name], mod.bias)
            setattr(parent, attr, cl)
            coded[name] = cl
    for p in student.parameters():
        p.requires_grad_(False)
    for cl in coded.values():
        for n, p in cl.named_parameters():
            if n.startswith("theta"):
                p.requires_grad_(True)
    return student, coded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, help="SRC_ARTIFACT_DIR=DST_ARTIFACT_DIR")
    ap.add_argument("--images", type=int, default=5005)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    base = timm.create_model(MODEL, pretrained=False)
    base.load_state_dict(load_file(str(WEIGHTS), device="cpu"), strict=True)
    base = base.to(device).eval()
    images = load_images(select_paths(args.images, 12345), MODEL).to(device)
    with torch.no_grad():
        teacher = torch.cat([F.log_softmax(base(images[i : i + 256]).float(), dim=1) for i in range(0, images.shape[0], 256)])
    for pair in args.pair:
        src, dst = (Path(x) for x in pair.split("=", 1))
        if (dst / "compressed_linear.pt").exists():
            print(f"[kd] skip existing {dst}", flush=True)
            continue
        t0 = time.time()
        obj = torch.load(src / "compressed_linear.pt", map_location="cpu", weights_only=True)
        student, coded = build_student(base, obj["layers"])
        student = student.to(device).eval()
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=args.lr)
        steps = args.epochs * ((images.shape[0] + args.batch - 1) // args.batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        step = 0
        for _ in range(args.epochs):
            order = torch.randperm(images.shape[0], generator=gen)
            for i in range(0, images.shape[0], args.batch):
                idx = order[i : i + args.batch].to(device)
                logp = F.log_softmax(student(images[idx]).float(), dim=1)
                loss = F.kl_div(logp, teacher[idx], log_target=True, reduction="batchmean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
        layers = {name: cl.tuned_entry(obj["layers"][name]) for name, cl in coded.items()}
        dst.mkdir(parents=True, exist_ok=True)
        torch.save({**obj, "layers": layers}, dst / "compressed_linear.pt")
        src_summary = src / "summary.json"
        info = json.loads(src_summary.read_text()) if src_summary.exists() else {}
        info.update({"variant": "kd_scales", "source": str(src), "kd": vars(args) | {"pair": pair, "final_loss": float(loss)}})
        (dst / "summary.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
        print(f"[kd] {src} -> {dst}: {step} steps, final KL {float(loss):.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
