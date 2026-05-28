# Experiment Overview

## imagenet_component_ablation

Tests whether the complete compressed-model system outperforms variants where important design choices are removed or replaced. The purpose is to separate the claimed source of the paper's improvement from generic effects of using any compressed model at the same memory target.

All compressed submissions in this experiment are evaluated under the same low-memory weight budget. The paper target uses 4-bit activations, and the `activation_bits` metric records whether a run satisfies that constraint; weight-only diagnostic runs must keep the same weight-memory budget and report full-precision activations explicitly.
