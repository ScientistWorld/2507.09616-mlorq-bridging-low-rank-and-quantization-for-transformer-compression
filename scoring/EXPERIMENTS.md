# Experiment Overview

## imagenet_component_ablation

Tests whether the complete compressed-model system outperforms variants where important design choices are removed or replaced. The purpose is to separate the claimed source of the paper's improvement from generic effects of using any compressed model at the same memory target.

## imagenet_component_ablation_2pc

Repeats the same compressed-model comparison on a larger validation subset. This experiment is intended to check whether the observed advantage remains visible when evaluation samples are doubled while keeping the model family, dataset source, and memory constraint fixed.
