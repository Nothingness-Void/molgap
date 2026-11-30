# Status

Closed (terminal). Run `pcqm-gptrans-real-tri-pair-500k-20261118-s42` (`nothingnessvoid/molgap-gptrans-real-tri-pair-500k-20261118-s42`, kernel id 145712047).
Updated 2026-11-20 JST.

- `pair_update_norm` = **CLOSED** (same-job reference).
- `real_tri_pair` = **NEGATIVE_UNDER_CONTRACT**, `failure_mode: below_gate`.
- Both arms completed 60/60 passes, 234,360 steps, over two Kaggle sessions (`v1` to pass 40, `v2` to pass 60); retrieved to `D:/molgap-artifacts/retrieved/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/version2`.
- Selected-EMA dev MAE (50K internal development): `pair_update_norm` pass 51 at 101.278879 meV; `real_tri_pair` pass 44 at 100.621663 meV. Pass-60: 101.482451 vs 101.168908 meV.
- Selected-EMA paired bootstrap delta **-0.657214980 meV**, 95% CI **[-1.178557780, -0.115650501] meV** (2000 resamples, seed 20261122, 50,000 aligned rows; `probability_better` 0.9915). Pass-40 delta -1.7165 meV, Pass-60 delta -0.3135 meV.
- Gate (`protocol.md`): `<= -3.0` meV and paired 95% upper bound `< 0`. The -0.6572 meV point estimate misses the material gate by > 2.3 meV; closes `NEGATIVE_UNDER_CONTRACT` (`below_gate`).
- Evidence: [evidence/dev_analysis.json](evidence/dev_analysis.json). Decision: [decision.md](decision.md).
- No tail-holdout or official validation/test roles were read; tail holdout remains unscored (one score per model).
