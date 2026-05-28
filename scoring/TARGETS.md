# Evaluation Targets

## Primary/Ablation: imagenet_component_ablation

Tests whether the reported accuracy comes from the claimed compression-system components rather than from a generic compressed-model pipeline.

- **Metric**: `top1_accuracy` (higher is better)
- **Constraint metric**: `weights_memory_pct` (lower is better; ablated and full variants must be compared at the same memory target)
- **Constraint metric**: `avg_weight_bits` (lower is better; equivalent average bit-width derived from the measured compressed weight memory)
- **Constraint metric**: `activation_bits` (lower is better; the paper's compressed target is 4-bit activations, while weight-only diagnostic runs must report 32-bit activations rather than hiding the deviation)
- **How to run evaluation**: evaluate the complete compressed model and the specified ablated variants on the same ImageNet validation protocol.
