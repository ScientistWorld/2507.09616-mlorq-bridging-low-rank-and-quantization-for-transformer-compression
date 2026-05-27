# Progress

## What Works

- Paper analysis, benchmark definition, and reference metrics are populated for ImageNet transformer compression.
- Implemented the core MLoRQ stages: Hessian-weighted low-rank SVD candidates, per-channel uniform quantization, Pareto frontier filtering, and memory-constrained global selection.
- Implemented a quantization-only baseline and a method-agnostic evaluator that reads compressed model artifacts.

## Results

- No reproduced scores yet. The first submitted job is a smoke test on DeiT-tiny/ImageNet subset to validate the pipeline.

## Remaining

- Run the smoke job and fix any container/runtime issues.
- Run the ViT-S 9.3% memory experiment once the smoke job succeeds.
- Compare MLoRQ against the quantization-only baseline and update `scoring/scores.json`.

## Issues

- The exact ImageNet download is license-gated; this workspace uses the available local ImageNet ImageFolder tree via `data/downloads/imagenet` while `scripts/download.sh` documents the required authorized placement for fresh clones.

## Deviations from Paper

- First smoke job uses DeiT-tiny and a small ImageNet validation subset instead of the paper's full ViT-S/DeiT-B/Swin-B experiments. This is a scale-down for runtime validation only; the computational steps remain MLoRQ's candidate search and assignment procedure.
- The initial implementation omits RepQ/ERQ activation correction and LoRAda adaptive rounding. The current target is to verify the core mixed low-rank and quantization allocation before extending to those optional/refinement stages.
