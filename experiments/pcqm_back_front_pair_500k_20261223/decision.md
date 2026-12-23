# Decision: DeMol3D expected-RBF back and half-size front (500K)

Verdicts under the frozen rules in `protocol.md`, scored once, 2026-12-23, `result.json`. Dev rows [501000,550000), 49,000
molecules, K=1 final EMA, paired block bootstrap. No tail, official valid or test row was read.

| Arm | dev MAE | minus stored C1 (92.005) | 95 % CI | verdict | median pass | per step |
|---|---:|---:|---|---|---:|---:|
| demol3d_exrbf | 93.069 | +1.064 | [+0.018, +2.040] | **DOES_NOT_BEAT_C1** | 500.4 s | 0.244 s |
| half_front | 91.549 | -0.456 | [-1.403, +0.490] | **NON_INFERIOR** | 412.0 s | 0.201 s |

**half_front** is non-inferiority only, not a gain (the interval covers 0), and it passes near the threshold: the upper end is
0.490 against a limit of 0.500. Post-hoc check, not part of the rule: with 10 other bootstrap seeds the upper end ran from
0.480 to 0.504 (2 of 10 above 0.5); with 50,000 draws 0.490. One training seed; the interval covers dev-row sampling only.

**demol3d_exrbf** does not beat C1. Report only, not judged: against its own sampled-distance run -2.504 [-3.887, -1.391]
(the input change helps this back end); the equal-weight mean with C1 against C1 -2.160 [-2.782, -1.532] (a two-model
ensemble). No second seed is required, since the BEATS rule was not met.

Run: kernel `nothingnessvoid/molgap-back-front-pair-500k` v1, source `7d0520490`, both arms completed 20 of 20 passes without a
pause; no traceback and no non-finite loss. Kernel wall 2.98 h, shared by both arms; summed pass time 2.77 h and 2.33 h.
Identity: the demol3d arm used the accepted M1 (same `m1_sha256` as the control) and the frozen DeMol3D stage-2 file
(`c71201bd...6ded`); the half_front arm has the control's M2, data and source identity and a different M1 (the half front).

Step time is median train seconds over 1,954 batches, not logged directly. Pass times are not judged: the arms shared a
kernel, and the control's 461.9 s came from another kernel. Peak memory 2.2 GB in both arms.
