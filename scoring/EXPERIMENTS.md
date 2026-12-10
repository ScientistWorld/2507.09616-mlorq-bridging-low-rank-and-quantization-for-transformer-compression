# Experiment Overview

## imagenet_vits_7p8pct

Asks how much ImageNet accuracy a pretrained vision transformer keeps when its weight matrices must fit in a very small memory budget (about 2.5 bits per weight on average). This is the high-compression regime, where naive low-bit storage collapses to near-chance accuracy.
- It shows whether a compression strategy can still pick a good representation for each layer when memory is scarce.
- The baselines are ablations of the reference pipeline and a simple uniform-precision allocation. On paired calibration seeds the reference beats them by 12–28 points, far more than seed noise.

## imagenet_vits_9p3pct

The same question at a moderate budget (about 3 bits per weight).
- Here several reasonable strategies land within about one point of each other, below full precision. Gains mostly come from how faithfully each layer's weights are reproduced, more than from how memory is split between layers.
- This experiment checks that a method that does well under high compression doesn't lose accuracy at the moderate budget.
