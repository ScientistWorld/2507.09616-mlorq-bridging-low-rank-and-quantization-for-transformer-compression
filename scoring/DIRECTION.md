# Research Direction

## Research Problem

Post-training compression of a pretrained vision transformer under an explicit weight-memory budget: keep as much ImageNet accuracy as possible when every weight matrix has to be stored in a few bits, without labels or retraining.

## Core Contribution of the Paper

The paper chooses a structured compressed representation for each layer under a global memory budget. It shows the biggest gains at high compression. In this gym that shows up as the gap at the 7.8 % budget between the reference and simpler or ablated strategies.

## Approach Scope

You may change anything that produces the artifact, for example:
- how each layer's representation is chosen and parameterised;
- how sensitivity or error is estimated;
- how memory is allocated across layers;
- how codes, scales and zero-points are fitted, including optimisation against the full-precision model on the unlabelled pool;
- how the calibration data is used.

The result must be a genuinely compressed set of `nn.Linear` weights for the same pretrained model, in the artifact format, within budget.

## Out of Bounds

- Using ImageNet labels, ImageNet-val images or external data to build or tune the artifact.
- Exceeding the memory budget, or trying to store information outside the counted codes. Per-row scales and zeros are free by definition and may not be misused to carry whole weight matrices; they are vectors of fixed length.
- Changing anything the evaluator pins: the backbone, the non-Linear tensors, preprocessing, activation precision, the test images.
- Editing the evaluators (`eval/`, `scripts/evaluate*.sh`) or the scores files by hand.
