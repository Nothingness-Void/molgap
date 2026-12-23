# Decision: compiled half-size front, end to end (500K)

Verdict under the frozen rule in `protocol.md`: **primary `PASS`, two-lane mean `PASS`, speed 2x `MET`**. Scored
2026-12-23, `result.json` (rescored identically at closure). Dev rows [501000,550000), 49,000 molecules, K=1 final EMA,
against the stored C1 (92.005 meV). No row >= 3,250,000, official valid or test was read.

**Claim:** at 500K, C1 behind the compiled half-size front is not worse than the current two-stage model, and the front
pass is more than twice as fast. This is a non-inferiority result, **not an accuracy gain**: the two-lane interval covers 0,
and the control ran on another card in another run mode. It says nothing about full scale.

| Lane | C1 dev MAE | minus stored C1 | 95 % CI | minus C1 behind the stored eager half front (91.549) |
|---|---:|---:|---|---|
| front-s42 (primary) | 91.037 | -0.969 | [-1.949, -0.023] | -0.513 [-1.258, +0.202] |
| front-s43 | 91.549 | -0.456 | [-1.342, +0.360] | -0.000 [-0.877, +0.867] |
| two-lane mean | | -0.713 | [-1.596, +0.101] | |

| Front pass, median, T4 | seed 42 | seed 43 | full-size front | ratio |
|---|---:|---:|---:|---|
| whole pass | 141.6 s | 141.8 s | 327.44 s | 2.31x, 2.31x |
| train only | 136.8 s | 136.9 s | 302.19 s | 2.21x, 2.21x |

The speed gain is compile and half size together, on the front pretraining only; the C1 finetune behind it stays eager
(about 405 s per pass here). The full-size front evaluated live and EMA weights each pass, the new one EMA only.

Run: kernel `nothingnessvoid/molgap-fast-half-front-500k`, source `753f4bb0b` (clean), dual T4; both lanes finished
60 front passes and 20 C1 passes without a pause; no traceback or non-finite loss. Release condition for the push (the
compiled FP32 C1 lane passed, +0.162 meV [-0.293, +0.585]) and the local smoke (job 1223-083956) preceded it.

Limits: one run per seed; both lanes share one kernel; intervals cover dev-row sampling only; seed 43 has no eager
half-front counterpart.
