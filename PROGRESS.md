# Progress

## What Works

- Paper analysis, benchmark definition, and reference metrics are populated for ImageNet transformer compression.
- Implemented the core MLoRQ stages: Hessian-weighted low-rank SVD candidates, per-channel uniform quantization, Pareto frontier filtering, and memory-constrained global selection.
- Implemented a quantization-only baseline and a method-agnostic evaluator that reads compressed model artifacts.

## Results

- Smoke job completed on DeiT-tiny with a 1-image-per-class ImageNet validation subset. This was a runtime validation only, not a paper-scale claim.
- Full precision DeiT-tiny: 73.2 top-1 at 100% linear-weight memory.
- Quant-only baseline: 49.0 top-1 at 9.29% linear-weight memory.
- MLoRQ: 47.1 top-1 at 9.29% linear-weight memory. The method executed and selected low-rank-quantized layers, but this tiny smoke setting does not support the paper's accuracy claim.
- ViT-S retry completed on the same 1-image-per-class ImageNet subset. Full precision scored 82.8 top-1 and quant-only scored 34.7 top-1 at 9.29% linear-weight memory, but MLoRQ scored only 20.2 top-1, so `core_claim` is not reached.
- A subsequent raw-SQNR run regressed to near-random accuracy because the unbounded global objective over-allocated precision to small layers and accepted destructive rank-1 candidates in large layers.

## Remaining

- Run the ViT-S 9.3% memory experiment now that the smoke job succeeds.
- Compare MLoRQ against the quantization-only baseline and update `scoring/scores.json`.

## Issues

- The exact ImageNet download is license-gated; this workspace uses the available local ImageNet ImageFolder tree via `data/downloads/imagenet` while `scripts/download.sh` documents the required authorized placement for fresh clones.
- The first ViT-S job failed during evaluation because a stale DeiT-tiny MLoRQ checkpoint from the smoke run had the same output directory name. Evaluation now checks artifact `model_name` metadata before loading, and `scripts/run.sh` clears the target run directories before rerunning the target experiment.
- The completed ViT-S run showed that the low-rank allocation was too aggressive in early transformer layers. The implementation has been corrected to use the paper's row-weighted Hessian SVD upper bound and the paper's SQNR-maximizing inter-layer objective before another ViT-S run.
- Raw SQNR was numerically unstable in the reduced evaluator. The inter-layer score now uses size-weighted log-SQNR, and the low-rank rank grid starts from a target-relevant minimum rank instead of rank 1.

## Deviations from Paper

- First smoke job uses DeiT-tiny and a small ImageNet validation subset instead of the paper's full ViT-S/DeiT-B/Swin-B experiments. This is a scale-down for runtime validation only; the computational steps remain MLoRQ's candidate search and assignment procedure.
- The initial implementation omits RepQ/ERQ activation correction and LoRAda adaptive rounding. The current target is to verify the core mixed low-rank and quantization allocation before extending to those optional/refinement stages.
