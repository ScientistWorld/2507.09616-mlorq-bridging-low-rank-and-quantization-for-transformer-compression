# Evaluation Targets

## Primary/Ablation: imagenet_component_ablation

Tests whether the reported accuracy comes from the claimed compression-system components rather than from a generic compressed-model pipeline.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; ablated and full variants must be compared at the same memory target)
- **Constraint metric**: `avg_weight_bits` (lower is better; equivalent average bit-width derived from the measured compressed weight memory)
- **Constraint metric**: `activation_bits` (lower is better; compressed variants follow the paper's 4-bit activation setting while full precision remains 32-bit)
- **How to run evaluation**: evaluate the complete compressed model and the specified ablated variants on the same ImageNet validation protocol.
