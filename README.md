# MLoRQ: Bridging Low-Rank and Quantization for Transformer Compression

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.09616"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.09616-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.09616](https://arxiv.org/abs/2507.09616) |
|:---|:---|
| **Domain** | Model Compression / Vision Transformers / Post-Training Quantization |
| **TL;DR** | The paper compresses pretrained transformers by jointly choosing per-layer low-rank factorizations and quantization bit-widths under a memory budget. |

## Summary

MLoRQ targets transformer deployment when weight memory is severely limited. The paper formulates compression as a constrained assignment problem over candidate compressed representations for each layer. It filters layer candidates with a Pareto search, solves a global allocation problem, and optionally refines quantization rounding with a low-rank-aware adaptive rounding step. Experiments report strong gains at 3-bit and 4-bit equivalent weight budgets on ImageNet, COCO, and GLUE.

## Problem

How can a pretrained transformer model be compressed for deployment under a strict weight-memory budget while preserving task accuracy? The benchmark asks for a compressed model that satisfies a specified relative weight-memory size and remains accurate on the original downstream task.

## The paper's method

MLoRQ introduces joint mixed low-rank and quantization compression for transformer weights. Instead of assigning only a bit-width per layer or only a rank per layer, it searches over both quantized full-rank weights and quantized low-rank factorizations under a global weight-memory constraint.

## Key results of the paper

- On ImageNet at 9.3% weight memory, the strongest reported MLoRQ setting reaches 77.804% Top-1 on DeiT-B versus 76.47% for ERQ-DQ at the same memory.
- On COCO at 9.3% model size, MLoRQ + ERQ + LoRAda improves Mask R-CNN with Swin-T from 27.2/28.9 APbox/APmask for ERQ to 33.7/32.9.
- In the component ablation, full MLoRQ outperforms variants with disabled Hessian-aware loss, naive adaptive rounding, or Hessian-aware mixed precision only.

## Run it

```bash
pip install sciworld
sw research 2507.09616 --mode innovate --agent claude-code
sw evaluate 2507.09616
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

