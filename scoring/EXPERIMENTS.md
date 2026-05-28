# Experiment Overview

## imagenet_component_ablation

Tests whether the complete compressed-model system outperforms variants where important design choices are removed or replaced. The purpose is to separate the claimed source of the paper's improvement from generic effects of using any compressed model at the same memory target.

## imagenet_3bit_classification

Measures ImageNet classification quality under the low-memory compressed-model constraint. The reproduced ViT-S entries use a larger two-image-per-class validation subset to check whether the observed advantage remains visible when evaluation samples are doubled while keeping the model family, dataset source, and memory constraint fixed.
