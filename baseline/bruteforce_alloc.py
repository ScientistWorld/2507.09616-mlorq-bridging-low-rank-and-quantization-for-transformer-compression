"""Brute-force allocation search (what the paper's two-stage search avoids).

Instead of a sensitivity proxy and an ILP, sample many random full-rank
2/3/4-bit allocations that fit the budget, quantize every layer with
MSE-clipped round-to-nearest, score each whole model end to end on unlabeled
calibration-pool images (top-1 agreement with the full-precision model, so no
labels are used) and keep the best. Writes ordinary artifacts.

python -m baseline.bruteforce_alloc --out-root tmp/study --name bruteforce_alloc_vit_s --trials 96
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file

from data.calibration import load_images, select_paths
from method.artifact import save_artifact
from method.mlorq_core import full_memory_bits, linear_layers, rtn_mse_quant

EXPERIMENTS = {"imagenet_vits_9p3pct": 9.3, "imagenet_vits_7p8pct": 7.8125}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    ap.add_argument("--weights", default="data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--name", default="bruteforce_alloc_vit_s")
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--trials", type=int, default=96)
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    model = timm.create_model(args.model_name, pretrained=False)
    model.load_state_dict(load_file(args.weights, device="cpu"), strict=True)
    model = model.to(device).eval()
    layers = linear_layers(model)
    names = [n for n, _ in layers]
    numel = {n: m.weight.numel() for n, m in layers}
    full_bits = full_memory_bits(model)
    original = {n: m.weight.detach().clone() for n, m in layers}
    quant = {(n, b): rtn_mse_quant(original[n], b) for n in names for b in (2, 3, 4)}
    images = load_images(select_paths(args.images, args.seed + 777), args.model_name).to(device)
    with torch.no_grad():
        target = torch.cat([model(images[i : i + 250]).argmax(1) for i in range(0, images.shape[0], 250)])

    def agreement(alloc: dict[str, int]) -> float:
        for n, m in layers:
            m.weight.data.copy_(quant[(n, alloc[n])].dequant())
        with torch.no_grad():
            pred = torch.cat([model(images[i : i + 250]).argmax(1) for i in range(0, images.shape[0], 250)])
        return float((pred == target).float().mean().item())

    for exp in [e for e in args.experiments.split(",") if e]:
        budget = EXPERIMENTS[exp] / 100.0 * full_bits
        rng = random.Random(args.seed)
        t0 = time.time()

        def fits(alloc):
            return sum(numel[k] * alloc[k] for k in names) <= budget

        def sample() -> dict[str, int]:
            alloc = {n: 3 for n in names}
            for n in rng.sample(names, rng.randint(0, 10)):
                alloc[n] = 4
            order = names[:]
            rng.shuffle(order)
            for n in order:
                if fits(alloc):
                    break
                if alloc[n] == 3:
                    alloc[n] = 2
            while not fits(alloc):
                n = rng.choice([k for k in names if alloc[k] > 2])
                alloc[n] -= 1
            return alloc

        best, best_score, history = None, -1.0, []
        for _ in range(args.trials):
            alloc = sample()
            score = agreement(alloc)
            history.append(score)
            if score > best_score:
                best, best_score = alloc, score
        for n, m in layers:
            m.weight.data.copy_(original[n])
        tensors = {n: [quant[(n, best[n])]] for n in names}
        meta = {"variant": "bruteforce_alloc", "experiment": exp, "trials": args.trials, "objective": "top-1 agreement with FP on unlabeled pool images",
                "best_agreement": best_score, "median_agreement": sorted(history)[len(history) // 2],
                "allocation": {f"{b}bit": sum(1 for v in best.values() if v == b) for b in (2, 3, 4)}, "seconds": time.time() - t0}
        save_artifact(args.out_root / args.name / exp, args.model_name, tensors, full_bits, meta)
        print(f"[bruteforce] {exp}: best agreement {best_score:.3f} (median {meta['median_agreement']:.3f}) {meta['allocation']}", flush=True)


if __name__ == "__main__":
    main()
