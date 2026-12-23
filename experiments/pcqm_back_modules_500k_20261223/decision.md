# Decision: distance-filtered messages and triangle update on the C1 back end (500K)

Verdict under the frozen rule in `protocol.md`: **`STOP_C1_ONLY` for both arms**. Scored once, 2026-12-23, `result.json`.
Dev rows [501000,550000), 49,000 molecules, K=1 final EMA, paired block bootstrap. No tail, official valid or test row was
read.

| Arm | dev MAE | minus stored C1 (92.005) | 95 % CI | verdict | median pass | vs control log |
|---|---:|---:|---|---|---:|---:|
| msgfilter (+227,328) | 92.319 | +0.314 | [-0.047, +0.659] | STOP_C1_ONLY | 516.3 s | 1.12 x |
| triangle, hidden 16 (+16,032) | 91.795 | -0.210 | [-0.502, +0.059] | STOP_C1_ONLY | 534.7 s | 1.16 x |

Both modules trained: the RMS of every zero-initialised output weight left zero (msgfilter 0.023 to 0.052, triangle 0.062 to
0.072). So these are trained nulls, not untrained ones.

As frozen, this closes only the C1-only version (module added in the C1 finetune on top of an M2 that never saw it). It says
nothing about either module in M2 pretraining, in the front, or at full scale.

Run: kernel `nvoid912/molgap-back-modules-500k` v1, source `ced02c200`, both arms completed 20 of 20 passes without a pause;
no traceback and no non-finite loss; kernel wall 3.06 h shared by both arms. The scorer confirmed the control's norm, data,
M1, M2 start and parent source hashes.

Limits: one seed per arm; stored control from another kernel, so the pass ratios are weak; the interval covers dev-row
sampling only.
