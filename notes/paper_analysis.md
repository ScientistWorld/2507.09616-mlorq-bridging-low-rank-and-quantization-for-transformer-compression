# MLoRQ Paper Analysis

## Citation

- Paper: `2507.09616`
- Title: MLoRQ: Bridging Low-Rank and Quantization for Transformer Compression
- Authors: Ofir Gordon, Ariel Lapid, Elad Cohen, Yarden Yagil, Arnon Netzer, Hai Victor Habi

## Problem

The paper addresses post-training compression of pretrained transformer models for resource-constrained deployment. The goal is to reduce weight memory while preserving downstream task accuracy, using only a small representative calibration set.

## Method Summary

MLoRQ defines, for each linear layer, a set of possible compressed representations:

- Quantization-only full-rank weights.
- Low-rank decomposed weights where both factors are quantized.

The algorithm has three main stages:

1. Compute Hessian-aware local candidate costs and memory footprints for each layer.
2. Keep Pareto-optimal intra-layer candidates, then solve a global integer linear program to select one candidate per layer under the weight-memory budget.
3. Optionally apply low-rank-aware adaptive rounding (LoRAda) after activation-quantization corrections such as RepQ or ERQ.

Important implementation details from the paper:

- Bit-width option set: `{2, 3, 4, 6, 8}`.
- Weights are quantized per output channel; activations are quantized per tensor.
- Main vision setup uses 1,024 calibration images for optimization and 32 representative images for activation-parameter search and Hessian computation.
- Hessian computation uses 100 iterations with batch size 32.
- LoRAda uses 20k gradient updates per layer with Adam, learning rate 0.3 except ViT-S at 0.01, and regularization factor 0.3.
- The reported compressed weight-memory percentage includes both low-rank and quantization storage, following the paper's equation (15).

## Reported Results Used In Reference

### ImageNet 3-bit classification

From Table 1, at 9.3% model size, approximately 3-bit average weights:

- Full-precision DeiT-B: 81.8 Top-1, 100% weights memory.
- RepQ-ViT DeiT-B: 58.92 Top-1.
- ERQ-DQ DeiT-B: 76.47 Top-1.
- MLoRQ + ERQ-DQ + LoRAda DeiT-B: 77.804 Top-1.
- Full-precision Swin-B: 85.27 Top-1, 100% weights memory.
- ERQ-DQ Swin-B: 79.98 Top-1.
- MLoRQ + ERQ-DQ + LoRAda Swin-B: 80.386 Top-1.

### Component ablation

From Table 5. The paper does not restate the memory target in the table caption, but the values align with the main low-memory setting; `reference.json` records the paper's 9.3% low-memory setting for these ablations.

- DeiT-B: disabled Hessian-aware loss 76.1, naive adaptive rounding 52.55, Hessian-aware MP 70.04, MLoRQ 76.12.
- ViT-S: disabled Hessian-aware loss 39.64, naive adaptive rounding 37.76, Hessian-aware MP 29.73, MLoRQ 46.55.

## Additional Results Not Yet Encoded

- COCO Table 3 reports APbox/APmask for Mask R-CNN and Cascade Mask R-CNN at 9.3% model size.
- GLUE Table 4 reports BERT-base compression at 16%, 12.5%, and 7.5% weight memory.
- Table 2 reports mixed activation precision comparisons on ImageNet at 12.5% and 18.75% weight memory.

These are useful candidates for extending the benchmark beyond the current ImageNet-focused reference.
