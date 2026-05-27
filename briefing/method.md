# Paper's Method

## Key Contribution

MLoRQ introduces joint mixed low-rank and quantization compression for transformer weights. Instead of assigning only a bit-width per layer or only a rank per layer, it searches over both quantized full-rank weights and quantized low-rank factorizations under a global weight-memory constraint.

## Approach

For each compressible linear layer, the method builds a candidate set containing quantization-only options and low-rank-plus-quantization options. The low-rank factors are obtained with a Hessian-aware SVD variant, and quantization parameters are chosen with Hessian-weighted error criteria.

The search is split into stages:

- **Intra-layer search** evaluates candidate rank/bit-width choices for each layer using a local Hessian-weighted loss and memory cost, then keeps only Pareto-optimal candidates.
- **Inter-layer search** solves a global integer linear program that selects one candidate per layer while satisfying the total weight-memory budget and minimizing normalized output error.
- **Optional refinement** applies a low-rank-aware adaptive rounding procedure, LoRAda, to optimize rounding choices for quantized full-rank weights or both factors of quantized low-rank layers.

The method is designed to combine with existing activation quantization corrections such as RepQ and ERQ.

## Main Claims

- **Primary claim**: Joint rank and bit-width assignment preserves higher accuracy than prior post-training compression methods at the same low weight-memory budget, especially around 3-bit average weights.
- **Secondary claim**: The approach extends beyond ImageNet classification to COCO detection/segmentation and BERT-base compression on GLUE.
- **Ablation claim**: Hessian-aware local losses, the global mixed-rank/precision search objective, and low-rank-aware adaptive rounding each contribute to the final accuracy.
