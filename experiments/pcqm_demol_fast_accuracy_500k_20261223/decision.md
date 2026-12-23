# Decision: accuracy of the fast training step for single DeMol-CIN (500K)

Verdict under the frozen rule in `protocol.md`: **`ACCURACY_FAIL`**. Scored 2026-12-23, `result.json`. Pass-60 EMA 0.999,
rows [501000,550000), 49,000 molecules. No tail, official valid or test row was read.

| Arm | role | stored eager run | fast step | difference | 95 % CI |
|---|---|---:|---:|---:|---|
| droppath010 | decides (limit 0.5) | 98.345 | 98.959 | **+0.614** | [-0.427, +1.709] |
| no_droppath | report only | 99.994 | 101.816 | +1.822 | [+0.632, +3.085] |

The deciding difference is above the limit and its interval covers both 0 and 0.5. The report-only arm is worse by an
interval that excludes 0. Under this rule the fast step is not adopted for DeMol-CIN accuracy runs. **One run per arm;
run-to-run spread was not measured**, so this does not show that the fast step causes the difference.

Reported beside it, never deciding (from `train_log.jsonl`, all 50,000 dev rows; stored values from
`../pcqm_demol_droppath_fast_500k_20261127/decision.md`):

| Arm | pass 60, stored / fast | best EMA 0.999 (pass), stored / fast |
|---|---|---|
| droppath010 | 98.032 / 98.624 | 97.428 (50) / 98.173 (50) |
| no_droppath | 99.687 / 101.548 | 97.932 (47) / 98.294 (37) |

Speed (both arms, 60 full passes each, Tesla T4): 49.4-49.7 ms per step, training 193-194 s per pass, evaluation about
44 s. The baseline ran on two shared lanes and is not a clean time reference. The nearest same-card number is the speed
study's eager step, 146.9 ms (another kernel, 200 timed steps), about 3x; this is a cross-kernel comparison.

Run: kernel `nothingnessvoid/molgap-demol-fast-acc-500k-s42` v1, source `fbb860285` (clean), dual T4, 4.12 h wall; both
arms finished 60 passes without a pause; no traceback or non-finite loss. Both captured 2 compiled graphs.
