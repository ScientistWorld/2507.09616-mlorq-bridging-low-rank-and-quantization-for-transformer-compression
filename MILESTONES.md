# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-28 00:39] - method_runs
- Implemented the paper's MLoRQ pipeline with Hessian-aware low-rank SVD candidates, quantized candidate generation, Pareto filtering, and memory-constrained inter-layer assignment.
- Verified the compressed model artifacts can be generated and evaluated end-to-end.

### [2026-05-28 00:58] - core_claim
- Reproduced the central reduced-scale ImageNet claim on ViT-S at a 9.3% linear-weight memory budget.
- Full precision ViT-S reached 82.8 top-1, quant-only mixed precision reached 41.2 top-1, and MLoRQ reached 43.4 top-1 at the same memory budget.
- The experiment uses the paper's mixed low-rank and quantization allocation procedure, with RepQ/ERQ activation correction and LoRAda refinement omitted as documented scale/scope deviations.
