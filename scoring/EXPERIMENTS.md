# Experiment Overview

## imagenet_component_ablation

Tests whether the complete compressed-model system outperforms variants where important design choices are removed or replaced. The purpose is to separate the claimed source of the paper's improvement from generic effects of using any compressed model at the same memory target.

All compressed submissions in this experiment are evaluated under the same low-memory weight budget and 4-bit activation setting, so improvements must come from better compression quality rather than extra numerical precision.
