# Evaluation Targets

## Primary/Ablation: imagenet_component_ablation

Tests whether the reported accuracy comes from the claimed compression-system components rather than from a generic compressed-model pipeline.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; ablated and full variants must be compared at the same memory target)
- **How to run evaluation**: evaluate the complete compressed model and the specified ablated variants on the same ImageNet validation protocol.

## Expanded/Main: imagenet_3bit_classification

Includes the paper's main low-memory ImageNet classification target. The reduced reproduction adds ViT-S scores evaluated on a larger two-image-per-class validation subset under the same 9.3% memory budget.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; compressed variants must remain at the same memory target)
- **How to run evaluation**: evaluate the complete compressed model and quantization-only baseline on the same larger validation manifest.
