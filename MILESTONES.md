# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 00:43] - method_runs
- Existing MLoRQ-style implementation runs end-to-end and writes compressed artifacts plus scores.
- Audit found the current implementation was not faithful enough to claim `core_claim`; the next submitted run adds a label-free diagonal Hessian/Fisher pass, Hessian-weighted quantizer selection, low-rank reconstruction-aware A-factor quantization, and an ILP assignment path.

### [2026-05-28 00:58] - method_runs
- Continuation audit kept the milestone at `method_runs` because the current scores predate the stricter implementation.
- Fixed the Hessian-aware SVD row scaling to match the paper's Eq. 11 diagonal bound, using sum_j sqrt(H_ij) rather than sqrt(sum_j H_ij).
- Local validation passes; next GPU job reruns the ViT-S 9.3% quant-only and MLoRQ experiment from fresh artifacts.
