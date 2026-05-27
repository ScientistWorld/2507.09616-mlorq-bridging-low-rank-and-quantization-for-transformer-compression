# Problem Definition

## Research Question

How can a pretrained transformer model be compressed for deployment under a strict weight-memory budget while preserving task accuracy? The benchmark asks for a compressed model that satisfies a specified relative weight-memory size and remains accurate on the original downstream task.

## Why It Matters

Transformer models are often too large for edge or resource-constrained devices. A useful compression system should reduce stored weights substantially without requiring full retraining or a large labeled training set.

## Success Criteria

A successful system produces a deployable compressed model that:

- Meets the target weight-memory ratio relative to the full-precision model.
- Maintains high task performance on the same evaluation data as the original model.
- Works across transformer backbones and tasks without relying on extra evaluation labels or test-set tuning.
