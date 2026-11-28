# Decision: GPT-T 20 layers, 200 passes (s42) at 3.25M rows

Status: CLOSED under the frozen rules in [protocol.md](protocol.md). The final EMA was scored once on `tail_holdout_v1` (128,606 rows). Official valid and test were not read. Evidence: [results/](results/).

## Verdict
NEGATIVE_UNDER_CONTRACT, failure_mode `below_gate`.

Claim, and nothing wider: at 3.25M rows, 20 layers, B1024, seed 42, one init, cosine schedule, 200 vs 60 passes shows no detectable change on `tail_holdout_v1` (86.815 vs 87.048 meV, bar 85.548).

## Facts
| Run | Tail MAE (meV) |
|---|---|
| This run, 200 passes, 20 layers | 86.815 |
| Lever C, 60 passes, 20 layers (control) | 87.048 |
| Arm D, 90 passes, 12 layers | 87.130 |

- Delta against lever C: -0.233 meV. The bar was 1.5 meV or more (tail <= 85.548). It was not met.
- This is one init and one run. The 0.233 meV move is inside what one init can do. Pass count and late-stage learning rate are confounded: the cosine schedule stretched with the pass count, so the two change together.
- Descriptive only: dev rows 0-49,999 are inside the training range. Dev error fell from 63.49 meV (lever C) to 48.96 meV while tail moved 0.23 meV.
- Cost: 23.5004 + 21.6125 = 45.11 A100 hours in two segments. There was no third segment (`sessions.jsonl`, `training_complete.json`: 200 passes, 634,600 steps).
- Attempt 1 of scoring was a model-load failure: the source pinned for it had 12 layers hard-coded. It produced no score. Its log is kept as `results/l20_200ep_s42.attempt1_load_error.log`.
- The second run used the source with `MOLGAP_GPTRANS_LAYERS` from commit 292b8fee9, and loaded the checkpoint exactly.
- Scoring used the frozen scorer (script sha256 756227a3...), directly, because no recorded dev MAE exists for this run. There is no dev cross-check. Trust rests on the exact-match load and the hashes in `results/`.
- Snapshots (`snapshots/pass_*.pt`) were not scored and must not be. Official valid and test were not read.

## Not claimed
Nothing here speaks to longer training in general, or to the official 200-pass recipe on the full 3.37M rows.

## RML closure
Terminal word `NEGATIVE_UNDER_CONTRACT`, failure_mode `below_gate`. effect_meV and ci_meV are null: there is no paired file, and the numbers above compare single runs. Roles: official_validation, test_dev and test_challenge untouched; `tail_holdout_v1` consumed as `metric_computed` once, not used for selection. Costs: device and wall hours measured, cpu and queue missing. Route: `legacy-terminal` then `terminal-pipeline` for action A002. Checkpoints and predictions stay outside the repo.
