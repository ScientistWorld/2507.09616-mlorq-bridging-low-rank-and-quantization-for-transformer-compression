# Evaluation Targets

Both experiments compress the same pretrained ViT-S and are scored by the same evaluator. They differ only in the weight-memory budget.

## Primary: imagenet_vits_7p8pct (weight 0.6)

Highest ImageNet top-1 when every `nn.Linear` weight is stored in at most 7.8125 % of its 32-bit memory (high compression).

- **Metric:** `top1_accuracy`, higher is better (hidden test, 10,000 ImageNet-val images).
- **Constraint metric:** `weights_memory_pct` ≤ 7.8125, recomputed from the stored integer codes. Over budget scores as a failed run. There is no reward for going below the budget.
- **Fixed setting:** 32-bit activations; every tensor other than the `nn.Linear` weights is pinned to the pretrained values.
- **Reference:** `mlorq_vit_s` 49.77 top-1. Seed σ is 4.4. Full precision is 81.33.
- **How to run evaluation:** `bash scripts/evaluate.sh` (visible slice) and `bash scripts/evaluate_test.sh` (hidden test).

## Secondary: imagenet_vits_9p3pct (weight 0.4)

The same task at a 9.3 % budget (about 3 bits per weight).

- **Metric:** `top1_accuracy`, higher is better.
- **Constraint metric:** `weights_memory_pct` ≤ 9.3, a hard constraint as above.
- **Fixed setting:** as above.
- **Reference:** `mlorq_vit_s` 72.28 top-1. Seed σ is 0.7. Full precision is 81.33.
- **How to run evaluation:** as above.
