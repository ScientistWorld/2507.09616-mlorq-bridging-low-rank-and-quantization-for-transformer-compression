# Evaluation

## What You Submit

For each experiment `<exp>` in {`imagenet_vits_9p3pct`, `imagenet_vits_7p8pct`},
write `checkpoints/<method>/<exp>/compressed_linear.pt` with `torch.save` (it
must load with `torch.load(..., weights_only=True)`):

```python
{"layers": {
    "<linear module name>": {            # one entry for EVERY nn.Linear, nothing else
        "kind": "quant",
        "bits": int,                     # 1..16
        "codes": int tensor [out, in],   # values in the signed range [-2**(bits-1), 2**(bits-1)-1]
        "scale": float tensor [out],
        "zero": float tensor [out],      # optional
    },
    "<another layer>": {
        "kind": "low_rank",              # weight = A @ B
        "bits_a": int, "codes_a": int tensor [out, r], "scale_a": float [out], "zero_a": float [out] (optional),
        "bits_b": int, "codes_b": int tensor [r, in],  "scale_b": float [r],   "zero_b": float [r]   (optional),
    },
}}
```

- A matrix is dequantized row by row: `scale[:, None] * (codes - zero[:, None])`.
- **Memory:** a quant layer costs `out * in * bits` bits, and a low-rank layer
  costs `r * (out * bits_a + in * bits_b)`. Scales and zeros are not counted. The
  experiment's memory is the sum over all layers, as a % of
  `32 * sum(out * in)`.
- Every other tensor of the model comes from the pinned pretrained weights.
  Only the `nn.Linear` weights come from your file.
- `<method>` is any directory name under `checkpoints/`. Names that start with
  `.` or `_` are ignored. Each directory is scored as its own method.

## Metrics

| metric | direction | role |
|---|---|---|
| `top1_accuracy` | higher is better | the only scored metric (coefficient 1) |
| `top5_accuracy` | higher is better | informational |
| `weights_memory_pct` | lower is better | **hard constraint**: must be ≤ the experiment's budget; no reward for going lower |

Experiment weights: `imagenet_vits_7p8pct` 0.6, `imagenet_vits_9p3pct` 0.4.

## Failures

The run scores the worst value in every metric of that experiment (top-1 0, top-5 0, memory 100 %) if any of these happens:
- the file is missing or doesn't load;
- a layer is missing, or there's an extra entry;
- a dtype or shape is wrong;
- a code is outside its bit range;
- a bit-width isn't an integer in 1..16;
- a scale is non-finite, or the rebuilt weights or logits are non-finite;
- the memory is over budget.

## How Scores Are Produced

- `bash scripts/evaluate.sh` / `bash scripts/evaluate_train.sh` score every method on the **visible slice**: 5,000 ImageNet-val images, 5 per class (`eval/train/train_manifest.json`). They write `scoring/scores.json` / `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` (no arguments) scores every method on the **hidden test**: 10,000 different ImageNet-val images, 10 per class. It writes a fresh `scoring/scores_test.json`. The test images and the pretrained weights are verified by hash.
- Both use the model's standard eval preprocessing (resize 248 bicubic, center crop 224, mean/std 0.5) at 32-bit activations.
- Seed noise: three calibration draws of the reference give top-1 σ ≈ 0.7 points at 9.3 % and σ ≈ 4.4 points at 7.8 %. Treat smaller differences as noise.
