# Evaluation

## Metrics

- **Top-1 accuracy (%)**: classification accuracy on ImageNet validation; higher is better.
- **Box AP / Mask AP**: COCO detection and instance-segmentation average precision; higher is better.
- **GLUE task metrics**: task-standard metrics such as accuracy, F1, Matthews correlation, and correlation scores; higher is better.
- **Weights memory (%)**: compressed model weight storage divided by full-precision weight storage; lower is better and must not exceed the experiment target.
- **Average weight bits**: equivalent average precision implied by the weight-memory target; lower is better when accuracy is held fixed.
- **Activation bits**: activation precision used during inference; compressed ImageNet experiments use 4-bit activations unless the paper states otherwise, while full precision uses 32-bit activations.

## Baselines and Targets

The main paper targets post-training compression of pretrained transformer models. Reference baselines include full-precision models and prior post-training compression methods such as AdaRound, BRECQ, QDrop, GPTQ, RepQ-ViT, ERQ, and ERQ-DQ for vision, plus TFWSVD, RankDyna, LPAF, OS+, and OliVe for language-model compression.

The core target is to improve task accuracy at the same compressed weight-memory budget. The headline ImageNet setting uses approximately 9.3% of full-precision weight memory, equivalent to about 3-bit average weights, with activations quantized to 4-bit unless otherwise stated.

## Evaluation Protocol

Evaluate on the standard validation split for the task: ImageNet validation for classification, COCO validation for detection and segmentation, and GLUE validation/test protocols for language understanding. Compare methods only when they use the same pretrained backbone, task, activation-precision setting, and weight-memory budget. Report the actual compressed weight-memory percentage alongside accuracy or AP so that accuracy gains cannot be obtained by violating the memory constraint.
