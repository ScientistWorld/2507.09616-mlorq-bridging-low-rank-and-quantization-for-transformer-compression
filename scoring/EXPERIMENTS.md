# Experiment Overview

## imagenet_component_ablation

Tests whether the complete compressed-model system outperforms variants where important design choices are removed or replaced. The purpose is to separate the claimed source of the paper's improvement from generic effects of using any compressed model at the same memory target.

All compressed submissions in this experiment are evaluated under the same low-memory weight budget. The paper target uses 4-bit activations, and the `activation_bits` metric records whether a run satisfies that constraint; weight-only diagnostic runs must keep the same weight-memory budget and report full-precision activations explicitly.

## Documented Expansion: imagenet_component_ablation_2pc

Broadens the component-ablation check to a two-image-per-class ImageNet validation subset while reusing the same compressed artifacts. This is an expansion sanity check for the minimum result: it tests whether the observed advantage persists when the evaluation set is doubled, with the same weight-memory and activation-precision metrics reported explicitly.

This result is stored in `scoring/expanded_scores.json` rather than `scoring/scores.json` because `reference.json` only contains paper-reported experiment keys accepted by `validate.py`.
