# Scientist Constraints

## Model

Compress the fixed pretrained ViT-S `vit_small_patch16_224.augreg_in21k_ft_in1k`. Only the weights of its 49 `nn.Linear` layers are yours to set. The evaluator takes every other tensor from the pinned pretrained file, which it checks by SHA-256. A different or larger backbone, extra layers, or changed biases / LayerNorms / embeddings cannot be expressed in the artifact.

## Data

- To build the compressed model, use only the pretrained model and the unlabelled ImageNet-train pool in `data/calib_pool_train.json` (5,005 images; load them with `data/calibration.py`).
- Do not use ImageNet labels or ImageNet-val images to build or tune the compressed model. Do not use external datasets either.
- The visible slice (`eval/train/`, 5,000 val images) is for measuring your variants only. Don't fit anything to it.
- The hidden test uses different val images and is never available to the method.

## Compression Budget

- The memory budget of each experiment is hard: 9.3 % and 7.8125 % of the 32-bit `nn.Linear` weight memory.
- The evaluator counts bits from the integer codes and their shapes, following `briefing/evaluation.md`. Anything over the budget scores as a failed run.
- Bit-widths are integers from 1 to 16. Per-row scales and zero-points are free, as in the paper's memory definition.

## Fixed Evaluation Setting

Activations are 32-bit and there is no activation quantization. Preprocessing is the model's standard eval transform. Neither is a knob.

## Compute

The hidden test only loads artifacts and runs inference. The compressed model has to be built beforehand, by your method, from the allowed data.

## Compliance Checklist

- [ ] Every `nn.Linear` has exactly one entry with integer codes in range. There are no other entries.
- [ ] Recomputed memory is within the experiment's budget.
- [ ] Only the pretrained model and the unlabelled train pool were used to build the artifact.
- [ ] No labels or val images were used for calibration or tuning.
