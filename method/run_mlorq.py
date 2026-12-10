"""Run MLoRQ (and the paper's ablation variants) for one calibration draw.

One shared pass computes the Label-Free Hessian, every layer's candidates, the
Pareto sets and their full-model SQNR; each requested variant then solves its
allocation for every budget, applies LoRAda and writes an artifact to
``<out-root>/<variant>_vit_s<suffix>/<experiment>/compressed_linear.pt``.

Variants
  mlorq                  the paper's method (quant + low-rank candidates, SQNR ILP, LoRAda)
  mlorq_no_lorada        same allocation, nearest rounding (no refinement stage)
  mp_only                "Mixed precision only" ablation (Sec. 6.4.1): no low-rank candidates
  hessian_aware_mp       "Hessian-aware MP [9]" ablation (Table 5): SQNR replaced by HAWQ-v2
  near_uniform_adaround  fixed near-uniform 3-bit allocation + the same rounding refinement
  near_uniform_rtn       fixed near-uniform 3-bit allocation, MSE-clipped round-to-nearest, no data
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file

from data.calibration import load_images, select_paths
from method.artifact import save_artifact
from method.lorada import lorada_model, nearest_model_tensors
from method.mlorq_core import (
    BIT_OPTIONS,
    Candidate,
    LayerCompressor,
    SqnrScorer,
    describe_solution,
    full_memory_bits,
    label_free_hessian,
    linear_layers,
    near_uniform_allocation,
    pareto_frontier,
    rtn_mse_quant,
    score_candidates_hawq,
    score_candidates_sqnr,
    solve_ilp,
    total_memory_bits,
)

EXPERIMENTS = {"imagenet_vits_9p3pct": 9.3, "imagenet_vits_7p8pct": 7.8125}
VARIANTS = ("mlorq", "mlorq_no_lorada", "mp_only", "hessian_aware_mp", "near_uniform_adaround", "near_uniform_rtn")
ARTIFACT = "compressed_linear.pt"


def log(msg: str) -> None:
    print(f"[mlorq {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--weights", type=Path, default=Path("data/downloads/vit_small_patch16_224.augreg_in21k_ft_in1k/model.safetensors"))
    p.add_argument("--out-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--suffix", default="")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--experiments", default=",".join(EXPERIMENTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calib-images", type=int, default=1024)
    p.add_argument("--hessian-images", type=int, default=32)
    p.add_argument("--hessian-iters", type=int, default=100)
    p.add_argument("--sqnr-images", type=int, default=256)
    p.add_argument("--rank-grid", type=int, default=16)
    p.add_argument("--k-inf", type=int, default=3)
    p.add_argument("--lorada-iters", type=int, default=20000)
    p.add_argument("--lorada-lr", type=float, default=0.01)
    p.add_argument("--lorada-reg", type=float, default=0.3)
    p.add_argument("--lorada-batch", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def method_dir(args: argparse.Namespace, variant: str) -> str:
    return f"{variant}_vit_s{args.suffix}"


def main() -> None:
    args = parse_args()
    variants = [v for v in args.variants.split(",") if v]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v}")
    experiments = {e: EXPERIMENTS[e] for e in args.experiments.split(",") if e}
    todo = [(v, e) for e in experiments for v in variants
            if not (args.out_root / method_dir(args, v) / e / ARTIFACT).exists()]
    if not todo:
        log("all requested artifacts already exist")
        return
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model = timm.create_model(args.model_name, pretrained=False)
    model.load_state_dict(load_file(str(args.weights), device="cpu"), strict=True)
    model = model.to(device).eval()
    full_bits = full_memory_bits(model)
    layers = linear_layers(model)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    t0 = time.time()

    data_variants = {v for v, _ in todo if v != "near_uniform_rtn"}
    need_lr = bool(data_variants & {"mlorq", "mlorq_no_lorada", "hessian_aware_mp"})
    need_sqnr = bool(data_variants & {"mlorq", "mlorq_no_lorada", "mp_only"})
    comps: dict[str, LayerCompressor] = {}
    union: dict[str, list[Candidate]] = {}
    quant_only: dict[str, list[Candidate]] = {}
    hawq: dict[str, list[Candidate]] = {}
    images = None
    if data_variants:
        paths = select_paths(args.calib_images, args.seed)
        log(f"loading {len(paths)} calibration images (ImageNet train pool, seed {args.seed})")
        images = load_images(paths, args.model_name).to(device)
        log(f"label-free Hessian: {args.hessian_iters} iterations on {args.hessian_images} images")
        hess = label_free_hessian(model, images[: args.hessian_images], args.hessian_iters, args.seed)
        log("intra-layer search: Hessian-aware SVD, quantization parameters, Pareto frontiers")
        n_all = n_union = 0
        for name, mod in layers:
            comp = LayerCompressor(name, mod.weight.detach(), hess[name], BIT_OPTIONS, need_lr, args.rank_grid)
            comps[name] = comp
            cands = comp.enumerate(need_lr)
            n_all += len(cands)
            quant_only[name] = pareto_frontier([c for c in cands if c.kind == "quant"])
            if need_lr:
                union[name] = pareto_frontier(cands)
                n_union += len(union[name])
        log(f"{n_all} candidates; {n_union} on the joint Pareto frontiers; {time.time() - t0:.0f}s")
        if need_sqnr:
            scorer = SqnrScorer(model, images[: args.sqnr_images])
            evals = 0
            if need_lr and (data_variants & {"mlorq", "mlorq_no_lorada"}):
                evals += score_candidates_sqnr(scorer, comps, union, args.k_inf)
            if "mp_only" in data_variants:
                evals += score_candidates_sqnr(scorer, comps, quant_only, args.k_inf)
            del scorer
            log(f"inter-layer metric: {evals} full-model SQNR evaluations on {args.sqnr_images} images; {time.time() - t0:.0f}s")
        if "hessian_aware_mp" in data_variants:
            hawq = {n: [copy.copy(c) for c in rows] for n, rows in union.items()}
            for rows in hawq.values():
                for c in rows:
                    c.phi = None
            score_candidates_hawq(comps, hawq)
        torch.cuda.empty_cache() if device.type == "cuda" else None

    for exp, pct in experiments.items():
        budget = pct / 100.0 * full_bits
        mlorq_solution = None
        for variant in variants:
            out = args.out_root / method_dir(args, variant) / exp
            if (out / ARTIFACT).exists():
                continue
            t1 = time.time()
            meta = {"variant": variant, "experiment": exp, "budget_pct": pct, "settings": settings}
            if variant == "near_uniform_rtn":
                alloc = near_uniform_allocation(model, budget)
                tensors = {n: [rtn_mse_quant(mod.weight.detach(), alloc[n])] for n, mod in layers}
                meta["allocation"] = {f"{b}bit": sum(1 for x in alloc.values() if x == b) for b in sorted(set(alloc.values()))}
                save_artifact(out, args.model_name, tensors, full_bits, meta)
                log(f"{exp} {variant}: saved ({time.time() - t1:.0f}s)")
                continue
            if variant in ("mlorq", "mlorq_no_lorada"):
                if mlorq_solution is None:
                    mlorq_solution = solve_ilp(union, budget)
                solution = mlorq_solution
            elif variant == "mp_only":
                solution = solve_ilp(quant_only, budget)
            elif variant == "hessian_aware_mp":
                solution = solve_ilp(hawq, budget)
            else:  # near_uniform_adaround
                alloc = near_uniform_allocation(model, budget)
                solution = {}
                for n, _ in layers:
                    match = [c for c in comps[n].enumerate(False) if c.bits == alloc[n]]
                    solution[n] = match[0]
            meta["allocation"] = describe_solution(solution)
            meta["memory_pct_selected"] = 100.0 * total_memory_bits(solution) / full_bits
            meta["selected"] = {n: c.describe() for n, c in solution.items()}
            if variant == "mlorq_no_lorada":
                tensors = nearest_model_tensors(solution, comps)
            else:
                log(f"{exp} {variant}: allocation {meta['allocation']}; LoRAda {args.lorada_iters} it/layer")
                tensors, stats = lorada_model(
                    model, solution, comps, images, args.lorada_iters, args.lorada_batch,
                    args.lorada_lr, args.lorada_reg, seed=args.seed, log=log,
                )
                meta["lorada"] = stats
            meta["seconds"] = time.time() - t1
            summary = save_artifact(out, args.model_name, tensors, full_bits, meta)
            log(f"{exp} {variant}: saved, memory {summary['memory_pct']:.4f}% ({time.time() - t1:.0f}s)")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
