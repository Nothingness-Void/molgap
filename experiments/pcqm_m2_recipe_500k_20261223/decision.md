# Decision: two M2 pretraining recipe changes (500K, Kaggle dual T4)

Verdict under the frozen rule in `protocol.md`: **`DROP` for both lanes**. Scored 2026-12-23, `result.json` (rescored
identically at closure). Dev rows [501000,550000), 49,000 molecules, C1 K=1 final EMA, paired block bootstrap. No tail,
official valid or test row was read.

| Lane | M2 clean-distance MAE | C1 dev MAE | minus stored m2s44 (91.900) | 95 % CI | verdict |
|---|---:|---:|---:|---|---|
| lambda01 (distance-loss weight 0.1) | 54.83 | 91.567 | -0.333 | [-1.418, +0.589] | DROP |
| clip5 (gradient clip 5.0) | 56.34 | 91.719 | -0.181 | [-1.134, +0.808] | DROP |

Both deltas are above the -0.4 meV screen; no replication. `lambda01` is near that line, inside the M2 seed spread (about
0.65 meV), with an interval that covers 0: no gain is claimed.

Run: kernel `nvoid912/molgap-m2-recipe-500k` v1, source `db0b2f5d1`, both lanes finished 50 M2 passes and 20 C1 passes without
a pause; no traceback. The changed values are logged (`M2_RECIPE` lines). The arms share the control's M1, norm, data and
source identity.

Limits: one frozen front, one seed per lane, stored control from another kernel; 500K rows only. It does not test either
change at 3.25M rows.
