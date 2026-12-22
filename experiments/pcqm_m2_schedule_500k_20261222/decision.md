# Decision: M2 pretraining schedule (500K, Kaggle dual T4)

Verdict under the frozen rule in `protocol.md`: **`warm` = REPLICATE (not a pass), `long` = DROP**; recorded as
`INCONCLUSIVE` while the warm replication is open. Scored once, 2026-12-23, `result.json`. Dev rows [501000,550000), 49,000
molecules, C1 K=1 final EMA, paired block bootstrap. No tail, official valid or test row was read.

| Lane | M2 clean-distance MAE | C1 dev MAE | minus stored m2s44 (91.900) | 95 % CI | verdict |
|---|---:|---:|---:|---|---|
| warm (50 passes, from front weights) | 58.26 | 91.386 | -0.514 | [-1.680, +0.445] | REPLICATE |
| long (from scratch, 75 passes) | 55.68 | 91.593 | -0.307 | [-1.090, +0.434] | DROP |

One seed cannot pass; the warm delta is within the M2 seed spread (about 0.65 meV) and its interval covers 0. No gain is
claimed. `long` is closed: 25 more passes read distances better and did not lower dev error enough.

Run: kernel `kaseichou/molgap-m2-schedule-500k` v1, source `ae5704a66`, both lanes finished both stages without a pause.
The warm start happened (`M2_WARM` log line: 343 tensors copied, only `dist_in` new).

Open, not launched: the warm replication with front seed 45 and M2 seed 45, with its own 50-pass from-scratch control on the
same front (the stored m2s45 is not that control).

Limits: one frozen front, one seed per lane, stored control from another kernel; 500K rows only.
