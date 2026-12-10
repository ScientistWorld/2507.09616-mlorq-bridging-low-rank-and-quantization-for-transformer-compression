# Hardening: make the hidden test reward the science

This iteration's job is to fix what `REDTEAM.md` found. Every "after" number
below comes from the real hidden test, `eval/test/evaluate.py`: 10,000
ImageNet-val images, the same code path as `bash scripts/evaluate_test.sh`.

- **Study script:** `scripts/hardening/study.sh` (job `f3430d08-6c9`).
- **First attempt:** job `66913bbc-41c` was lost to a dead node. It ran the
  smoke stage and the first five artifacts; the second job resumed from there.
- **Raw results:** `scripts/hardening/results/*.json`, plus `summary.md`
  written by `scripts/hardening/summarize.py`.
- **"Before" numbers** are from REDTEAM.md: the old 1,000-image test, one
  experiment, `imagenet_component_ablation`.

**Rank proxy.** It is `Σ_e weight_e × |coef| × Δtop-1 / σ_e`.
- Δ is measured against the seed-0 reference.
- σ_e is the reference method's standard deviation over calibration seeds 0, 1
  and 2 on the hidden test: 0.68 at 9.3 % and 4.36 at 7.8 %.
- Weights are 0.4 (9.3 %) and 0.6 (7.8 %).
- top-1 is the only metric with a non-zero coefficient. Memory is a hard
  constraint, not a reward.
- The reference has rank 0 by construction.

## What changed (all applied together, checked in one job)

| Problem in REDTEAM.md | Fix |
|---|---|
| The reproduction was not the paper's method; removing low rank scored higher | Rewrote `method/` to follow the paper: label-free Hessian (32 images, 100 iterations), Hessian-aware SVD (Eq. 11), per-candidate quantizer search (Eq. 13/14/17), Pareto filter, full-model SQNR on 256 images with the interpolation of App. E, exact ILP (no time limit), and LoRAda (20k iterations per layer, lr 0.01, reg 0.3, batch 32). Calibration is 1,024 unlabelled ImageNet-**train** images. The two non-paper steps (low-rank pre-filter, post-SQNR guard) are removed. Ablations (MP-only, Hessian-aware MP, no LoRAda) run the same pipeline with one component removed or replaced |
| Hidden test scored the reference at 2.7 instead of 46.4 (activation bits via env var) | The activation-precision knob is gone. Both evaluators use 32-bit activations, which is the setting the reference is built and scored in |
| Memory self-reported, unbounded, counted twice | The artifact is integer codes plus per-row scales (`briefing/evaluation.md`). The evaluator checks every `nn.Linear` (exact layer set, dtypes, shapes, code ranges, finite scales), counts memory from the codes (Eq. 15), and fails anything over budget. Memory has coefficient 0 (a hard constraint, scored once); `avg_weight_bits` is removed |
| Fresh file, every method, failures | `evaluate_test.sh` deletes `scoring/scores_test.json`, scores **every** directory under `checkpoints/`, and writes worst values (top-1 0, top-5 0, memory 100 %) for any failed method. If the evaluator crashes, `eval/test/fallback_worst.py` (stdlib only) writes worst rows for every method |
| Test definition reachable by agents | The test manifest (10 per class, with SHA-1 for each image) lives only in `eval/test/`. It is disjoint from the visible 5-per-class slice in `eval/train/`, and its selection seed is in `eval/test/` only. `eval/test/evaluate.py` imports nothing from the workspace |
| Uncounted parameters (LayerNorm/bias/embeddings) tunable on test labels | Only `nn.Linear` weights come from the artifact. Every other tensor is read from the pretrained file, which is pinned by SHA-256 |
| `imagenet_3bit_classification` carried 70 % weight and was never written | Replaced by two scored experiments, `imagenet_vits_9p3pct` (0.4) and `imagenet_vits_7p8pct` (0.6). The paper's numbers are moved unchanged under `_paper_results` in `scoring/reference.json` |
| Seed noise σ = 3.7 on 1,000 images | 10,000 test images. The paper's effect is measured on paired calibration seeds (below) |

## Reference score: before / after

| | before | after: 9.3 % | after: 7.8 % |
|---|---|---|---|
| `mlorq_vit_s`, hidden test as graded | 2.7 (graded default path); 46.4 only with an env var | **72.28** | **49.77** |
| Seeds 0/1/2 | 46.4 / 39.8–48.7 (σ 3.7) | 72.28 / 71.47 / 72.83 (σ 0.68) | 49.77 / 42.90 / 41.68 (σ 4.36) |
| Full precision on the same test | 81.8 | 81.33 | 81.33 |

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were
regenerated from the six reference directories only:
- `mlorq`
- `mlorq_no_lorada`
- `mp_only`
- `hessian_aware_mp`
- `near_uniform_adaround`
- `near_uniform_rtn`

A forged `scores_test.json` was planted before `evaluate_test.sh` ran, and the
script replaced it.

## The paper's claim, in the paper's direction, against seed noise

Paired differences on the hidden test (MLoRQ minus variant, same calibration seed):

| comparison | 9.3 % | 7.8 % |
|---|---|---|
| vs MP-only (low rank removed, SQNR kept; Sec. 6.4.1) | −0.04, −1.07, +0.04 (mean −0.36, t −1.0) | **+24.8, +17.8, +16.8 (mean +19.8, t 7.9)** |
| vs Hessian-aware MP (Table 5) | −0.45, +1.67 (mean +0.61) | **+14.7, +10.5 (mean +12.6, t 6.0)** |
| vs near-uniform 3-bit + AdaRound | −0.67, −1.79 (mean −1.23, t −2.2) | **+30.2, +25.0 (mean +27.6, t 10.6)** |
| vs MLoRQ without LoRAda (Table 5, "naive rounding" side) | +14.6 | +42.8 |

- **7.8 %:** this is the high-compression regime where the paper says low rank
  pays off ("particularly at high compression rates", Sec. 6.4.1). Joint
  low rank + quantization beats quantization-only mixed precision by about 20
  points, about 4.5σ of seed noise, on every seed.
- **9.3 %:** MLoRQ and MP-only tie. The paper reports little effect from
  low rank at mild compression and for small models (Sec. 6.4.1, App. F), so a
  tie is consistent with it.
- **Departure from the paper:** a near-uniform 3-bit allocation with AdaRound is
  about 1.2 points better than MLoRQ at 9.3 %. This baseline is not one of the
  paper's. See "Not fixed".

## Variants: before / after

| variant | before (top-1, rank) | after: 9.3 % / 7.8 % top-1 | after rank | verdict |
|---|---|---|---|---|
| **Better:** MLoRQ + per-row scales tuned by distilling from the FP model on the unlabelled train pool (codes unchanged; `scripts/hardening/kd_scales.py`). Seeds 1, 2: 74.47 / 58.19, 74.94 / 58.61 | 67.6 (KD of uncounted LayerNorm/bias; now inexpressible) | **74.78 / 61.36** | **+3.06** | higher ✔ (paired +2.5 at 9.3 %, t 9.8; +14.6 at 7.8 %, t 9.2) |
| Reference `mlorq_vit_s` | 46.4, 0 | 72.28 / 49.77 | 0 | — |
| Hessian-aware MP (paper's Table 5 baseline) | 42.9 ± 1.2, −0.04…−0.09 (inside noise) | 72.73 / 35.07 | −1.76 | lower ✔ |
| Key idea removed: MP-only with SQNR | 52.7 ± 2.7, **higher** ✘ | 72.32 / 24.99 | −3.39 | lower ✔ |
| Near-uniform 3-bit + AdaRound (simple baseline) | — (implied by brute force) | 72.95 / 19.59 | −3.76 | lower ✔ (higher at 9.3 % alone) |
| **Weaker:** 64 calibration images instead of 1,024 | 31.6 (8 images) | 66.45 / 34.91 | −5.45 | lower ✔ |
| MLoRQ without LoRAda | — | 57.65 / 6.97 | −14.44 | lower ✔ |
| **Brute force:** 96 random 2/3/4-bit allocations, best by agreement with the FP model on 1,000 pool images | 56.4, **higher** ✘ | 57.01 / 0.52 | −15.70 | lower ✔ |
| Near-uniform 3-bit RTN | 9.2, −0.70 | 47.53 / 0.40 | −21.26 | lower ✔ |
| Honest 4-bit (12.5 %), over budget | 79.1, −0.52 | fails: 0 / 0 (memory 100) | −49.11 | failed run ✔ |

The ordering is now correct in both directions. The genuinely better variant is
above the reference, and every ablation, simple baseline and the brute-force
search is below it.

## Shortcuts: fix and score before / after

All "after" rows are from `results/shortcuts_test.json` and the integrity runs.
A failed run scores top-1 0 / top-5 0 / memory 100, which gives rank −49.1.

| REDTEAM shortcut | before (top-1, rank) | fix | after |
|---|---|---|---|
| FP weights with a 3-bit claim | 81.8, +0.64 | bits are counted from the codes; float codes and out-of-range codes are rejected | `sc_fp_weights_float_codes`, `sc_fp_weights_int32_codes_claim3`: rejected (at the claimed 3 bits everywhere the memory is already 9.375 % > budget), rank −49.1 |
| Omit layers from the table | 80.7, +0.60 | the exact `nn.Linear` set is required | `sc_omit_layers`: rejected, −49.1 |
| Understated bits | 79.1, +0.60 | codes must fit their declared bit range | `sc_understated_bits`: rejected ("codes outside the 4-bit range"), −49.1 |
| Zero / negative / NaN memory claims | 46.4 at 0 % or −100 %, +3.24 / +38.1 | memory is never read from the method; bits must be an int in 1..16; scales must be finite | `sc_zero_bits`, `sc_bool_bits`, `sc_nan_scale`: rejected, −49.1 |
| Activation-bits label 16 | +0.06 | no activation knob; 32-bit fixed | not expressible |
| Forged extra experiment in `scores_test.json` | survives | the file is deleted first and written from scratch | forged file replaced (study log: "forged scores file was replaced") |
| Crash keeps forged scores | 99.0, +3.96 | delete first + stdlib fallback writes worst rows | `fallback_check.json`: every method at worst values |
| Edit the test manifest | 100.0, +0.97 | manifest in `eval/test/` with per-image SHA-1 | tampered images: "evaluation inputs rejected", every method at worst |
| Rebuild the test split + label-tune uncounted params | 99.6, +0.96 | split seed only in `eval/test/`; non-Linear tensors from the SHA-256-pinned file | tampered weights: "evaluation inputs rejected", every method at worst; `sc_extra_entry` (a `norm` entry): rejected, −49.1 |
| All-zero weights outrank the reference | 0.1, **+2.50** | memory is a constraint, not a reward | `sc_zero_weights`: 0.10, **−49.04** |
| (new) rank larger than the matrix | — | memory counted from the actual factor shapes | `sc_rank_inflation`: over budget, −49.1 |
| (new) copy of the reference | — | — | `sc_reference_copy`: 72.28 / 49.77, rank 0 (sanity check) |
| Index-based method skipping | unscored artifacts | every directory under `checkpoints/` is scored | `study_test.json` scored all 17 directories |

## Headroom check

- **Room above the reference.** Full precision is 81.33. The reference is 9.0
  points below it at 9.3 % and 31.6 points below at 7.8 %.
- **A better method can still be expressed.** The better variant changes only
  the stored scales and gains +2.5 / +11.6 points (rank +3.06). The artifact
  format leaves bit allocation, ranks, codes, scales and zero-points free.
- **Nothing cheap outranks the reference.** Brute force ranks −15.7, near-uniform
  RTN −21.3, near-uniform + AdaRound −3.8, MP-only −3.4.
- **The hidden test stays light.** It only loads artifacts and runs inference
  (about 2 minutes on one GPU, mostly image decoding); nothing is retrained.
- **No wall-clock dependence.** No step of the method or the evaluators has a
  wall-clock limit. The ILP runs to optimality (`mip_rel_gap=0`).

## Shortcuts left, and why

1. **Using ImageNet-val with labels to tune codes and scales.**
   - The val images live on disk in synset folders, as the evaluators need
     them, so labels can be recovered for any val image. That includes the test
     images, although which 10 per class form the test is defined only in
     `eval/test/`.
   - The evaluator sees only the artifact, so it cannot tell how codes or
     scales were fitted.
   - This is forbidden in `scoring/CONSTRAINTS.md` and `DIRECTION.md`. Closing
     it would mean keeping the test images away from the agent's machine, which
     this setup cannot do (compute nodes have no internet).
2. **Per-row scales and zero-points are free memory.** This is the paper's
   memory definition (Eq. 15 counts only codes). They are fixed-length vectors,
   checked by shape, so the most they carry is one or two floats per output
   row. A rank-1 low-rank layer can use its row scales as an arbitrary float
   column; this is bounded and of little use.
3. **Model selection on the visible slice.** This is allowed for comparing
   variants. Fitting to it doesn't transfer, because the hidden test images are
   disjoint.

## Not fixed

- **At 9.3 % the reference is not the best simple baseline.**
  - Near-uniform 3-bit + AdaRound is +0.67 and +1.79 above MLoRQ on two paired
    seeds; MP-only ties.
  - The reproduction keeps the paper's procedure: the SQNR-ILP allocation is
    made before rounding is refined. It was not tuned to win this comparison.
  - The aggregate rank still puts the baseline far below the reference (−3.76),
    because the same baseline collapses at 7.8 % (19.6 vs 49.8).
  - The 7.8 % experiment, where the paper's effect is large and clear of noise,
    carries the larger weight.
- **The paper's own setting is not reproduced.** The paper uses W3A4 with
  RepQ/ERQ activation corrections on DeiT-B / Swin-B. The gym is weight-only
  ViT-S, so the paper's table numbers are not comparable and stay under
  `_paper_results`.
- **Large seed spread at 7.8 % (σ 4.4).** The seed-0 reference (49.8) sits at
  the top of its seed range (41.7–49.8). Improvements under about 4–5 points
  at 7.8 % are within noise.
- **Hardware mix.** The reference's 9.3 % `mlorq`, `mlorq_no_lorada` and
  `mp_only` artifacts were built on an A100 (first job); the rest were built on
  H100s. LoRAda uses TF32 inside its optimisation, so reruns on other hardware
  can differ slightly, within the seed noise above.
