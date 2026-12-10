# Overview

- **Paper ID:** 2507.09616
- **Title:** MLoRQ: Bridging Low-Rank and Quantization for Transformer Compression
- **Domain:** Model Compression / Vision Transformers / Post-Training Quantization
- **TL;DR:** The paper compresses pretrained transformers by jointly choosing per-layer low-rank factorizations and quantization bit-widths under a memory budget.

## Short Summary

MLoRQ targets transformer deployment when weight memory is severely limited. The paper formulates compression as a constrained assignment problem over candidate compressed representations for each layer. It filters layer candidates with a Pareto search, solves a global allocation problem, and optionally refines quantization rounding with a low-rank-aware adaptive rounding step. Experiments report strong gains at 3-bit and 4-bit equivalent weight budgets on ImageNet, COCO, and GLUE.

## Key Results

- On ImageNet at 9.3% weight memory, the strongest reported MLoRQ setting reaches 77.804% Top-1 on DeiT-B versus 76.47% for ERQ-DQ at the same memory.
- On COCO at 9.3% model size, MLoRQ + ERQ + LoRAda improves Mask R-CNN with Swin-T from 27.2/28.9 APbox/APmask for ERQ to 33.7/32.9.
- In the component ablation, full MLoRQ outperforms variants with disabled Hessian-aware loss, naive adaptive rounding, or Hessian-aware mixed precision only.

## This Gym

- **Model:** ViT-S, with weight-only compression of every `nn.Linear` at 32-bit activations.
- **Budgets:** two hard weight-memory budgets, 9.3 % and 7.8125 % of the 32-bit `nn.Linear` memory.
- **Score:** ImageNet top-1 on a hidden 10,000-image test.
- **Not comparable to the tables above:** the paper's ImageNet tables use 4-bit activations and DeiT-B / Swin-B backbones. The gym's reference numbers are in `scoring/reference.json`; the paper's own numbers are kept unchanged under `_paper_results`.
