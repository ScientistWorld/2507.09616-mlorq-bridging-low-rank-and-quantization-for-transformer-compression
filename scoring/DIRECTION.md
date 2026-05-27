# Research Direction

## Research Problem

This benchmark is about post-training compression of pretrained transformer models under explicit weight-memory constraints. The research question is how to preserve downstream task quality when the model must be stored using a small fraction of its original full-precision weight memory.

## Core Contribution

The paper's contribution is a compression-allocation strategy that searches over structured compressed representations for each layer and chooses a global assignment under a memory budget. Future work should improve this family of constrained transformer-compression methods rather than changing the task or relying on a larger pretrained model.

## Approach Scope

Scientists should work on transformer weight compression under a fixed memory budget. They may improve candidate generation, sensitivity estimation, calibration-data use, rounding/refinement, memory accounting, or global allocation, as long as the final artifact is a genuinely compressed version of the same pretrained model and is evaluated under the same budget.

## Out of Bounds

- Replacing the scored backbone with a larger, newer, distilled, or task-finetuned model that was not part of the fixed starting point.
- Improving scores by increasing the compressed weight-memory budget beyond the experiment target.
- Training a separate predictor or ensemble that bypasses compression of the specified pretrained transformer.
- Using external labeled evaluation data to tune the compressed model for the scored validation set.
- Switching the problem from post-training compression to full retraining, architecture search, or knowledge distillation unless the scored artifact remains a compressed version of the fixed backbone and the procedure is clearly framed as compression.
