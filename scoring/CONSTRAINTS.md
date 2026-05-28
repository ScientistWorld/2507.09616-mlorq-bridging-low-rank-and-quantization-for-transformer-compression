# Scientist Constraints

## Model

For the main ImageNet target, use the same pretrained transformer backbone named by the experiment. The paper's reference tables include DeiT-B, Swin-B, and ViT-S settings; the reproduced score in this workspace is the ViT-S component-ablation setting. Do not replace the backbone with a larger or newer architecture to obtain accuracy gains. The paper evaluates post-training compression of fixed pretrained models, so changing the base model would change the problem.

## Data

Use ImageNet validation for classification evaluation and a small representative calibration subset drawn from the ImageNet training data or an equivalent unlabeled calibration split. Do not train or tune on ImageNet validation labels. Do not add external labeled data for the scored ImageNet experiments.

## Compression Budget

The scored compressed methods must report and satisfy the same weight-memory budget as the experiment key. For `imagenet_3bit_classification` and `imagenet_component_ablation`, compressed methods must stay at approximately 9.3% of full-precision weight memory, equivalent to about 3-bit average weights. Accuracy improvements obtained by using materially more weight memory are out of scope.

Compressed methods in these experiments must also use the paper's 4-bit activation setting during evaluation. The full-precision reference remains at 32-bit activations. Accuracy gains obtained by evaluating compressed weights with full-precision activations are not comparable to the paper's compressed-inference protocol.

## Evaluation

Report task accuracy and memory from the compressed artifact that is actually evaluated. The evaluator must not silently substitute full-precision weights, ignore low-rank factors, or recompute a different compression setting during scoring.

## Compliance Checklist

- [ ] Uses the experiment-specified pretrained backbone, not a larger replacement.
- [ ] Uses ImageNet validation only for evaluation, not calibration-label tuning.
- [ ] Reports actual compressed weight memory for every scored method.
- [ ] Compressed submissions for the 3-bit experiments are at approximately 9.3% full-precision weight memory.
- [ ] Compressed submissions use 4-bit activation evaluation, not full-precision activations.
- [ ] Scores are computed from the submitted compressed artifact.
