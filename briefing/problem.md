# Problem Definition

## Research Question

How accurate can a pretrained vision transformer stay when its weights must be
stored in a small, fixed fraction of their original memory, without retraining
on labelled data?

## The Task in This Gym

- **Model:** the pretrained ViT-S `vit_small_patch16_224.augreg_in21k_ft_in1k`
  (timm). Its 81.3 % top-1 on the hidden test is the ceiling.
- **What is compressed:** the weight matrix of every `nn.Linear` layer (49
  layers, including the classifier head). Every other tensor (biases,
  LayerNorms, patch embedding, position embedding, class token) stays at its
  pretrained value and cannot be changed.
- **Budgets:** two experiments, each with a hard cap on the compressed
  `nn.Linear` weight memory, given as a percentage of its 32-bit size:
  - `imagenet_vits_9p3pct`: 9.3 % (about 3 bits per weight);
  - `imagenet_vits_7p8pct`: 7.8125 % (about 2.5 bits per weight).
- **Activations:** stay at full precision (32-bit) in both experiments.
- **Data you may use:** the pretrained model itself, plus an unlabelled pool of
  5,005 ImageNet *training* images (`data/calib_pool_train.json`, loaded by
  `data/calibration.py`). No labels, no validation images and no external data
  may be used to build the compressed model.
- **Output:** for each experiment, one file of integer codes and per-row scales
  per layer (the format is in `briefing/evaluation.md`). The evaluator rebuilds
  the weights, counts their memory from the codes, and measures ImageNet
  accuracy.

## Why It Matters

Transformers are often too large for edge devices. Low-bit storage loses
accuracy quickly, especially below 3 bits per weight. Post-training methods
that keep accuracy at a given memory cost, using only a little unlabelled data,
make deployment practical without retraining.

## Success Criteria

A higher ImageNet top-1 at the same or lower weight memory, in both
experiments. The 7.8 % budget is the hard regime: there the reference is far
below full precision, so it has the most room for improvement. At 9.3 % the
reference is about 9 points below full precision.
