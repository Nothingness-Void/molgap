# Decision: C1 distance loss, removal and timing (500K, Kaggle dual T4)

Verdict: NEGATIVE_UNDER_CONTRACT (`below_gate`). Neither contrast meets the frozen rule. Stop both. No replication, no early-only test against stock.

## What was tested
C1 is the 20-pass Gap stage that sits on the frozen distance front. During it, a distance loss (the CE term, weight 0.5) may be on or off in each half of the run. The accepted M2 start and the front were reused, not retrained. Seed 42, fixed rows [0, 500000) for training, 39,080 updates.
Rule frozen in `protocol.md` before training: pass needs delta <= -1.0 meV and a 95% interval whose upper end is below 0. Pass-20 EMA, one forward, 49,000 development rows [501000, 550000), paired bootstrap of 49 blocks of 1,000 rows, 2,000 draws, seed 0.

## Result (Gap MAE, meV; candidate minus control; `result_off.json`, `result_timing.json`)
| Contrast | Kernel | Control | Candidate | Delta | 95% interval | Pass |
|---|---|---|---|---|---|---|
| Removal: never (0 / 0) minus always (0.5 / 0.5) | kaseichou/molgap-c1-aux-off-500k-s42 | 91.4209 | 91.4105 | -0.0104 | [-0.7711, +0.7176] | no |
| Timing: early (0.5 / 0) minus late (0 / 0.5) | nvoid912/molgap-c1-aux-timing-500k-s42 | 91.3887 | 91.3846 | -0.0041 | [-0.4676, +0.5365] | no |

Both deltas are about 0.01 meV against a bar of 1.0. Both intervals cross zero. Each contrast is read inside its own kernel; there is no cross-kernel ranking (protocol.md).

## What it means
Taking the distance loss away from C1 does not change the Gap error. Moving it from the first ten passes to the last ten does not change it either. At this scale, after M2 pretraining, the C1 Gap error does not depend on this loss. This answers removal and timing only. It says nothing about the fixed 0.5 versus 0.1 decision, which stays independent. A timing win would not have beaten stock anyway; neither contrast supports any model change.

## Limits
- One init seed, one run per lane. Lanes inside a kernel share batch order and the M2 start.
- Kernels ran on two accounts. Platform noise is inside each contrast, not between them.
- Development rows were read once for the verdict. Per-pass dev numbers appear in logs; nothing was selected from them.
- The two v1 jobs failed before the engine was built (the seed was missing); v2 binds seed 42. Schedules and gates were not changed. Quota spent on v1 is unknown.
- Tail holdout v1, official validation and test were not read.

## Registration
Registered after the run, 2026-12-21. Both kernels were version 2 at source `e292943de`, status COMPLETE, all four lanes exit 0, mounts are each owner's fixed mirror (same manifest digest `630d3004...`).
One RML terminal covers this trajectory (the tool closes once per trajectory). It is keyed on the removal action `c1-aux-off-500k` (the primary screen): `effect_meV` -0.0104, `ci_meV` [-0.7711, +0.7176], `failure_mode` `below_gate`. The timing result (-0.0041 [-0.4676, +0.5365]) is bound as evidence (`result_timing.json`, `evidence/pair_run_timing.json`), not as a second terminal.
Role use: development consumed (rows [501000, 550000) read for the verdict, `selection_used` false); official train prefix [0, 500000) read; tail holdout v1, official validation, test untouched.
Cost (wall, measured from retrieved status): kaseichou 2.577 h on one dual T4; nvoid912 2.624 h on one dual T4. Queue and CPU hours unknown. RML records only the first; the second stays in this file (the terminal cannot take a second action).
