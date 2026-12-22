# Decision: pcqm_fast_backbone_500k_20261223 (compiled fast backbone for the C1 finetune)

Verdict under the frozen rule in `protocol.md`: **`PASS` for both modes** (compiled FP32 and compiled FP16), C1 finetune only.
Scored 2026-12-23, `result.json` (rescored identically at closure). Dev rows >= 501,000 (49,000 molecules), K=1 final EMA,
seed 42, against the stored FP32 eager seed-42 run of `pcqm_c1_passes40_500k_20261216` (92.131 meV). No tail, official valid or
test row was read.

| Mode | dev MAE | minus stored FP32 eager | 95 % CI | limit | train s/pass | vs 448.1 |
|---|---:|---:|---|---:|---:|---:|
| compiled FP32 | 92.293 | +0.162 | [-0.293, +0.585] | +0.5 | 320.8 | 1.40 x |
| compiled FP16 | 92.503 | +0.372 | [-0.064, +0.780] | +0.5 | 313.6 | 1.43 x |

Run: kernel `nothingnessvoid/molgap-fast-backbone-c1-acc` v1, source `d2649bcd2`, both arms 20 of 20 passes without a pause,
no traceback, no non-finite loss.

T4 step time (batch 256, timing kernel, `results_t4_timing.json`), C1: 228.2 ms old, 155.2 compiled FP32 (1.47 x), 144.3
compiled FP16 (1.58 x). M2 1.38 x / 1.53 x, M1 1.49 x / 1.69 x. Front step time with the half-size front is in
`results_t4_half.json` (step time only).

Limits, binding on any use:

- The rule is on the point estimate. Both intervals reach above +0.5, so non-inferiority is not shown.
- One seed per mode, and compiled dropout draws differ from eager. A second seed is needed before full-scale use.
- FP16 is **not** cleared for M1 or M2 pretraining, and compiled accuracy for M1 and M2 is untested in either precision.
- The target of 2 x per pass is **not reached** for the back end (1.40 to 1.43 x per pass).
- The pass times compare two different kernels, and the scorer does not check the container image.

No default changes here. Next step if wanted: a second C1 seed of compiled FP32.
