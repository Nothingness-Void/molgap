# Decision: C1 Stage 3 denoising weight 0.5 vs 0.1 at 500K (Kaggle dual T4)

Verdict: NEGATIVE under the frozen gate. The weight 0.1 does not reach the size the rule asks for. The gate is not met, so no replication is nominated.
The interval excludes 0, but the effect is less than half of the -1.0 meV the rule requires. Branch only, no push.

## What was tested
Both lanes fine-tune the same frozen 35-pass front and the same M2 start (seed 42) for 20 passes, 39,080 updates. One lane has distance denoising weight 0.5
(control, `lambda050`); the other has 0.1 (candidate, `lambda010`). Nothing else differs. Rule frozen in `protocol.md` at bc581d6be before training:
replicate only if delta <= -1.0 meV and the upper 95% bound is below 0.

## Result (dev rows [501000, 550000), 49,000 molecules, final EMA, K=1; `result.json`)
| arm | weight | dev MAE (meV) |
|---|---|---|
| control `lambda050` | 0.5 | 91.517 |
| candidate `lambda010` | 0.1 | 91.033 |

Effect (candidate minus control) -0.483 meV, 95% paired block CI [-0.884, -0.056] (49 blocks of 1,000 rows, 2,000 draws, seed 0). `replicate` is false:
-0.483 is above the -1.0 line.

## What it means
Less denoising helps a little at this scale and the gain is not noise on these rows. But it is about 0.5 meV, half the bar, and in the range the project
already sees between inits and platforms (see the init-noise study; one run per arm here). A weight cut is not a lever worth a replication. The route
"lower the Stage 3 denoising weight" is closed on this contract.

## Limits
- One init (seed 42), one run per arm. Both lanes share the batch order and the start, so the CI covers row sampling, not init spread. The effect could
  move by a few tenths of a meV with another init.
- The CI is on the dev rows only. These rows have been read many times in this project. Per-pass dev MAE sits in the train logs (monitoring only);
  no stop and no snapshot was chosen from it. The endpoint is the final EMA, fixed in advance.
- The two lanes ran on two T4s in one kernel without deterministic kernels, so a part of the 0.48 meV may be kernel noise.
- Only 0.5 and 0.1 were tried. Weight 0 and other values are untested.
- Tail holdout v1, official validation and test were not read.

## Registration
Registered after the run on 2026-12-21. Prospective record `T-pcqm-c1-lambda-denoise-500k-20261219`. Outcome `NEGATIVE_UNDER_CONTRACT`, `failure_mode`
`below_gate`. `effect_meV` -0.483, `ci_meV` [-0.884, -0.056]. Role use: development consumed (rows [501000, 550000) read for the verdict, never for
selection); official train prefix [0, 500000) read and trained; tail holdout v1, official validation and test untouched. Cost: Kaggle account
`nothingnessvoid` (owner), kernel `molgap-c1-lambda-denoise-500k-s42` version 2, 2.54 h wall (9,125 s) on one dual T4 kernel, both lanes exit 0.
Version 1 failed at start in both lanes (a seed bug, fixed in 9e1713236) and ran no update.
