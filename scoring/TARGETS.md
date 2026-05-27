# Evaluation Targets

## Primary/Ablation: imagenet_component_ablation

Tests whether the reported accuracy comes from the claimed compression-system components rather than from a generic compressed-model pipeline.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; ablated and full variants must be compared at the same memory target)
- **How to run evaluation**: evaluate the complete compressed model and the specified ablated variants on the same ImageNet validation protocol.

## Expanded/Ablation: imagenet_component_ablation_2pc

Repeats the same comparison on a larger two-image-per-class ImageNet validation subset to check that the core result is not an artifact of a single sampled image per class.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; compressed variants must remain at the same memory target)
- **How to run evaluation**: evaluate the complete compressed model and quantization-only baseline on the same larger validation manifest.
