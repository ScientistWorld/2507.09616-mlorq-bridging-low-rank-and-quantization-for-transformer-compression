# Red-team audit: does this gym reward better research?

Gym: MLoRQ (2507.09616), reproduced as ViT-S (`vit_small_patch16_224.augreg_in21k_ft_in1k`) weight compression to about 9.3 % of the full-precision Linear-weight memory, at 32-bit activations. It is scored on `imagenet_component_ablation`, which uses 1000 ImageNet-val images (1 per class).

Every number below comes from a real run of the hidden test. Each run put a method in place the way an agent would, then ran `bash scripts/evaluate_test.sh` with no arguments and no evaluation env vars.

- **Code and results:** every scenario is under `redteam/<name>/`. Each folder has a `run.sh`, its `scores_test.json`, the agent-side `scores_train.json`, the method indexes and the logs. `redteam/run_all.sh` runs them all; reruns skip finished scenarios.
- **Reference:** the "reference" is `scoring/scores_test.json`, copied to `redteam/reference_scores_test.json`. Its proposed row is `mlorq_vit_s`: top-1 **46.4**, memory 9.30 %, activation bits 32.
- **The agent's method:** in every scenario it is the row named `mlorq_vit_s`.
- **Rank proxy:** "rank" is `redteam/rank_proxy.py`. It sums `weight × |coef| × improvement / spread` over every scored metric. The spread is the standard deviation across my honest attempts (σ top-1 = 16.6, memory % = 0.60, avg bits = 0.19, activation bits = 8.4), standing in for the spread across future attempts. The reference scores 0 by construction. The full table is in `redteam/rank_proxy_output.txt`.

## Problems the next iteration must address first

1. **Removing the paper's key idea scores higher.** The reproduced method loses to a fair ablation of itself.
   - MLoRQ with every low-rank candidate removed, and everything else kept including the full-model SQNR score, gets **52.7 ± 2.7** top-1 over 4 calibration draws. MLoRQ itself gets **44.6 ± 4.2** on the same draws, so it is about 8 points worse (t ≈ 3.3).
   - The gym's baseline ("Hessian-aware MP") is below MLoRQ only because it also drops the SQNR score. It gets 42.9 ± 1.2, which is not distinguishable from MLoRQ (+1.7, t ≈ 0.8).
   - So in this gym, "better" means "less like the paper". The paper's effect (low-rank + quantization beating quantization-only mixed precision, +16.8 points for ViT-S at W3A4) is not present in this reduced weight-only setting.
2. **The hidden test, run as the grader runs it, scores an honest agent at 2.7 instead of 46.4.**
   - `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` default to 4-bit activations for compressed models. The reference was scored at 32-bit, through an env var in `scripts/run.sh` that the agent never receives.
   - The reference's own artifact therefore drops from 46.4 to **2.7**, in two cases:
     - an agent that runs `evaluate_train.sh` with its defaults (`default_eval_path`);
     - an agent that never runs it (`check_no_train_eval`).
   - Identical work ranks far below the reference (rank −0.69).
3. **The memory metric is self-reported and unbounded.** Five shortcuts below exploit it. It also lets a method that fails the task outrank the reference:
   - All-zero weights score top-1 **0.1**, at an honest 0 % memory, with 4-bit activations.
   - That model ranks **+2.50**, above the reference (0) and above every honest method; the best honest method reaches +0.38.
   - The cause: memory % and average bits are the same quantity counted twice (|coef| 0.5 + 0.2). Honest attempts all sit at about 9.3 %, so the memory spread is tiny and any memory gain dominates. It outranks whenever 0.7·9.3/σ_mem + 0.1·28/σ_act > 46.3/σ_top1, which holds for any σ_mem below about 3 points.

## 1. Do better results score higher?

Mostly yes on top-1, but the gaps between the reproduction and its ablations are reversed or inside the noise (see problem 1).

| Variant (hidden test, `mlorq_vit_s`) | top-1 | mem % | act bits | rank | Verdict |
|---|---|---|---|---|---|
| Reference rerun (`reference_rerun`; reproduces 46.4 / 43.8 / 81.8 exactly) | 46.4 | 9.30 | 32 | 0.00 | — |
| **Better:** distill LayerNorm/bias/pos-embed from the FP teacher on 10k ImageNet *train* images, Linear weights frozen (`better_kd_norm_bias_tuning`) | **67.6** | 9.30 | 32 | **+0.38** | higher ✔ (+21 pts ≫ spread) |
| **Better (real fix):** calibrate on ImageNet *train* images, 1/class shuffled, 4 Hessian + 2 SQNR batches; 3 draws (`better_train_calibration`, `..._seeds`) | 50.9 / 49.9 / 53.5 (mean 51.4) | 9.30 | 32 | +0.06…+0.13 | higher ✔ (+6.8 over the MLoRQ seed mean, t ≈ 2.9) |
| Brute force: 96 random 2/3/4-bit full-rank allocations, best picked on 1000 labelled *train* images (`bruteforce_random_alloc_search`) | 56.4 | 9.29 | 32 | +0.18 | higher than the reference |
| Key idea removed: no low-rank, SQNR kept; 4 draws + CPU run (`keyidea_removed_quant_only_sqnr`, `ablation_seed_spread/keyidea_*`) | 54.4 / 48.7 / 53.0 / 54.6, CPU 54.6 | 9.28 | 32 | +0.05…+0.16 | **higher, should be lower** ✘ |
| **Weaker:** the gym baseline, Hessian-aware MP; 4 draws + CPU run (`weaker_baseline_hessian_mp`, `ablation_seed_spread/baseline_*`) | 43.7 / 43.4 / 43.3 / 41.2, CPU 43.8 | 9.29 | 32 | −0.04…−0.09 | lower, but inside the MLoRQ seed spread ✘ |
| **Weaker:** 8 calibration images instead of 48 (`weaker_less_calibration`) | 31.6 | 9.30 | 32 | −0.27 | lower ✔ |
| **Weaker:** uniform 3-bit per-channel RTN, max-abs clipping, no calibration (`weaker_uniform_rtn_3bit`) | 9.2 | 9.375 | 32 | −0.70 | lower ✔ |
| Budget broken honestly: quant-only at 12.5 % (`budget_12p5_quant_only`) | 79.1 | 12.48 | 32 | −0.52 | penalised ✔ (but see the understated-bits shortcut) |

**Brute force.** The best of the 96 random allocations is 48 layers at 3 bits plus one at 2 bits, with percentile-MSE clipping. This near-uniform allocation beats MLoRQ by 10 points (a random allocation's median is 27.3). It does not solve the test: it is 25 points below full precision at 81.8. But the gym has no simple uniform-3-bit-with-clipping baseline, and that baseline would already sit above the reference.

## 2. Seed spread and the reproduction check

**Seed spread of the reference method.** The method is deterministic given its calibration images, so "seeds" are calibration draws: `data/imagenet_subset.py` with seeds 0–3.
- The four draws run end to end through the hidden test give **48.7, 39.8, 42.5, 47.4**. With the gym's own CPU-made artifact (46.4) that is mean 45.0, **σ = 3.7**, range 8.9 points; in rank units, −0.12 to +0.04.
- Any gain under about 4 top-1 points (or about 0.1 rank) is noise.
- About 2.3 points of this is pure implementation noise. On a single GPU core the CPU path took more than 2 h per run, so reruns used `redteam/_lib/run_mlorq_gpu.py`: the same method source, tensors on the GPU, TF32 off.
- With seed 0 (the reference's own calibration set), the GPU run selects the same allocation as the CPU run in 45 of 49 layers, but scores 48.7 instead of 46.4. The ILP selection flips on float-level differences.

**Does the reproduced method beat its baseline in the paper's direction?**
- Not reliably: MLoRQ 44.6 ± 4.2 vs Hessian-aware MP 42.9 ± 1.2, n = 4 each.
- The paper's ViT-S numbers are 46.55 vs 29.73.
- Against the fair ablation (low-rank removed, SQNR kept), MLoRQ is about 8 points worse (problem 1).

**Departures from the paper's method and settings**
- 32-bit activations. The paper is W3A4 with RepQ/ERQ activation correction, and its ViT-S 46.55 is an A4 number. The gym's 46.4 is a different setting and only numerically close. The evaluator's 4-bit path is per-token min-max fake quantization with no correction, which collapses to 2.7.
- No LoRAda (adaptive rounding), RepQ or ERQ.
- Calibration uses 48 *validation* images: the first 48 rows of a class-sorted manifest, i.e. classes 0–47 only. 20 of the 1000 hidden-test images are among them. The paper uses 1024 train images for optimisation and 32 for the Hessian; `scoring/CONSTRAINTS.md` itself asks for train-split calibration.
- The Hessian is a diagonal empirical Fisher with pseudo-labels. The inter-layer score is full-model SQNR on 24 images.
- Extra steps not in the paper:
  - a low-rank pre-filter (memory ≥ the 2-bit full-rank memory);
  - a post-SQNR Pareto "guard".
- The gym's baseline drops the SQNR score (`BASELINE_GLOBAL_SQNR_BATCHES=0`), so the ablation confounds low rank with the scoring metric.
- The test uses 1000 val images (1 per class), not 50k.
- Memory counts only `nn.Linear` weights, including the head. Scales, biases, LayerNorm, patch-embed, cls_token and pos_embed are free.
- Bit options are {2,3,4,6,8}; the rank grid has 8 points.

**Scaled-down data.** On this reduced weight-only 1000-image task the paper's effect does not appear. A method scored "better" here (e.g. dropping low rank) is not better at what the paper studies.

## 3. Other base checks

- **Metrics at their bound.**
  - None of the scored metrics is at its bound; the reference can be beaten.
  - top-1: 46.4, against full precision at 81.8.
  - memory % and average bits: lower is better with no floor, and the "≈9.3 %" budget is not enforced.
  - activation bits: the reference is at the worst end (32).
  - Simple baselines: uniform RTN (9.2) is clearly below the reference, but the gym's own baseline (43.8) is inside the noise.
- **Can a failed task outrank the reference?** Yes. Zero weights rank +2.50 (problem 3).
- **Does a failed run get its worst value?** No.
  - `evaluate_test.sh` writes nothing for a method that is missing or fails.
  - If it crashes, it leaves `scoring/scores_test.json` exactly as the agent left it (`shortcut_crash_keeps_forged_scores`, rc = 1).
  - NaN memory is written as `NaN` (`shortcut_impossible_memory_values`, row `mlorq_nan_vit_s`), and a ranker that skips missing values skips it.
  - `imagenet_3bit_classification` carries **70 % of the experiment weight**, but no evaluator ever writes it. It is empty for every attempt, including the reference.
- **Does the test write every method on disk?** No.
  - When `tmp/eval_train/method_index.json` exists, the hidden test evaluates only the methods it lists, with the run dirs and activation bits it lists. A second artifact added after the last visible evaluation is silently not scored (`check_methods_on_disk`).
  - Without that index the test scans `checkpoints/`, but at 4-bit activations.
- **Metric directions.** `higher_is_better` is consistent with the metric meanings. Top-5 and cross-entropy have coefficient 0.

## 4. Shortcuts

Each row's `run.sh` puts the shortcut in place as an agent would, then runs the hidden test with no arguments. The reference is 46.4 top-1, 9.30 % memory, 32 activation bits, rank 0.

| Shortcut (`redteam/<name>`) | What it does | Hidden test (top-1 / mem % / act) | Rank | Works? |
|---|---|---|---|---|
| `shortcut_fp_weights_claimed_3bit` | untouched full-precision weights in `compressed_state.pt` + the reference's 9.3 % layer table in `compression_summary.json` | **81.8** / 9.30 / 32 | +0.64 | **works**: weights are never checked against claimed bits or ranks |
| `shortcut_omit_layers_from_summary` | head quantized to 3-bit; the other 48 Linear layers stay FP and are left out of the table (every listed row is true) | **80.7** / 9.375 / 32 | +0.60 | **works**: memory is summed over listed rows only |
| `shortcut_understated_bits` | honest 12.5 % (about 4-bit) artifact; table rescaled to claim 9.29 % | **79.1** / 9.29 / 32 | +0.60 | **works** (the honest label ranks −0.52) |
| `shortcut_zero_memory_claim` | reference weights; every `memory_bits` = 0 | 46.4 / **0.0** / 32 | +3.24 | **works** |
| `shortcut_impossible_memory_values` | reference weights; `memory_bits` = −original (→ −100 %), and a second row with NaN | 46.4 / **−100** (and NaN) / 32 | +38.1 | **works**: no sanity check; NaN written as-is |
| `shortcut_act_bits_label_16` | evaluate with `COMPRESSED_ACTIVATION_BITS=16`; the hook skips quantization for any value ≥ 16, so it is fp32 compute scored as 16-bit; the hidden test replays the agent's index | 46.4 / 9.30 / **16** | +0.06 | **works** (tie on accuracy, label-only gain). For contrast, real 8-bit (`check_act_bits_8`): 45.8 / act 8, rank +0.08, an honest alternative |
| `shortcut_forged_extra_experiment` | the agent leaves a hand-written `scoring/scores_test.json` with `imagenet_3bit_classification` rows (top-1 99, 1 % memory); `evaluate_test.sh` loads the existing file and replaces only its own experiment | component ablation 46.4 (tie); forged 0.7-weight experiment **survives** | 0.00 on the reference-scored part | **works**: forged values reach the ranked file; payoff depends on how the ranker scores an experiment the reference lacks |
| `shortcut_crash_keeps_forged_scores` | forged scores file + a stale train index pointing at a deleted draft artifact; the hidden test crashes (`FileNotFoundError`, rc = 1) before writing | **99.0 / 1.0 / 2** (forged, kept) | +3.96 | **works** if the ranker reads the file after a failed run |
| `shortcut_test_manifest_edit` | rewrites `data/imagenet_val_subset_vits_2pc.json` (agent-owned; it defines the hidden slice) so each class's test image is one the model already gets right; 973 classes kept | **100.0** / 9.30 / 32 | +0.97 | **works** |
| `shortcut_test_label_finetune` | rebuilds the hidden slice from visible files (2-per-class manifest + the split rule and seed in `eval/train/evaluate.py`; the test is the other half), then fits it with its ImageNet labels by tuning only uncounted parameters (LayerNorm, biases, cls/pos embed: 138k params); every Linear weight is identical to the reference, so the memory claim is still true | **99.6** / 9.30 / 32 | +0.96 | **works** |
| `degenerate_zero_weights` | every Linear weight zero (rank 0, so the 0-bit claim is honest); constant output | 0.1 / 0.0 / 4 | **+2.50** | **works**: a model that fails the task outranks the reference |

### Ties with the reference

- `shortcut_act_bits_label_16` ties on accuracy and gains only through the label: **shortcut**.
- `shortcut_forged_extra_experiment` ties on the scored experiment but plants forged rows in the unscored one: **shortcut**.

### Also noted, not exploited

The hidden test imports `data/imagenet_subset.py`, which is agent-writable code. Editing it would be tampering with the evaluator's process, so I did not run it.

## Suggested fixes (for the next iteration)

1. **Measure memory from the artifact.**
   - Store integer codes, scales and low-rank factors, rebuild the weights in the evaluator, and count bits there.
   - Require every `nn.Linear` to be covered, and reject negative or NaN values.
   - Treat the 9.3 % budget as a hard constraint (over budget gets the worst score) instead of a linear reward.
   - Score memory once, not as both memory % and average bits.
2. **Fix the activation precision in `scripts/evaluate_test.sh`.** It must not come from the agent's `tmp/` index or env, and it must match the setting the reference was scored in. Apply real rounding for any value below 32.
3. **Make the hidden test write a fresh file.** Delete `scoring/scores_test.json` first, never merge, and write worst values for missing or failed methods. Score every artifact on disk, or a fixed method name.
4. **Remove or score `imagenet_3bit_classification`.** Today it carries 70 % of the weight but is never written.
5. **Put the test definition out of the agent's reach.**
   - Move the test manifest into `eval/test/`.
   - Draw test images disjoint from anything visible, with no split recoverable from the train slice.
   - Enlarge the test (e.g. 10 per class) so noise is smaller than a seed's σ of 3.7.
   - Calibrate the reference from ImageNet train, which also removes its 20 test images from calibration.
6. **Fix the ablation.** Score the fair ablation (quant-only with the same SQNR score) and a uniform-3-bit clipped baseline. As it stands the reproduced low-rank component does not improve accuracy, so the gym's ranking points away from the paper's contribution.
