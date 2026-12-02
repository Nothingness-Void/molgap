# PPGN and SSWL full-capacity pairs at 500K (preregistration)

Written before any 500K training. Pure 2D. Target: gap (eV), PubChemQC B3LYP, ordinary molecules.
No result is read until the runs finish.

## Question and decision

At 100K, both mechanisms beat their same-job control but trailed GPT-T, and both dev curves still fell
at passes 40-60 while the cosine LR went to zero. Two things could cause that fall: the LR annealing,
or data/capacity that the model has not used up. This run decides one thing:

**Do we scale PPGN and/or SSWL further (more rows, more passes, wider), or stop?**

| Arm | Question it answers |
|---|---|
| `ppgn_matmul`, `ppgn_separable` | Does the matmul effect (-15.6 meV at 100K) survive 5x rows? |
| `sswl_dual`, `sswl_single` | Does the second-axis effect (-5.8 meV at 100K) survive 5x rows? |
| `ppgn_matmul_hold`, `sswl_dual_hold` | Is the late-third fall LR annealing, or unfinished learning? |

The two hold arms are the only LR-vs-data control. Each is a branch, not a full run: it restarts from
its base arm's pass-40 snapshot (EMA, weights, optimizer) and keeps the pass-40 LR (0.28 of peak) for
passes 41-60 instead of annealing to zero. It costs one third of a full arm and shares passes 1-40 with
its base, so it changes only the last third. We keep it because without it a "still falling" curve cannot
decide scale-up. We do not run hold arms for the controls: they answer no separate decision.

## Data and roles

Train rows 0-499,999 and development rows 500,000-549,999 of the fixed 500K dataset
(`pcqm4mv2-ogb-fixed-500k-scnet-v1`, read-only mount, manifest SHA-256
`630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`, every shard hash checked). Seed 42.
Dev predictions are saved every pass.

**Protected roles.** `tail_holdout_v1` (rows 3,250,000-3,378,605), official valid and test are never read,
tuned on, selected on or uploaded. This protocol uses development rows only for every arm comparison,
curve reading and checkpoint choice. If a final checkpoint is ever scored on the tail set, that happens once,
offline, through `platforms/local/pcqm_tail_holdout_eval.py`, after the decision below, and never changes it.
**Checkpoint rule:** the fixed endpoint, the pass-60 EMA. Nobody picks a "best" pass by dev or tail score.
The runner keeps no best-pass state. Pass 40 (2P/3) is a fixed reading point, not a pick.

## Recipe (unchanged from the accepted 100K screens except rows and passes)

Models are byte-for-byte the 100K models (`models.py`; 2,252,033 / 2,252,033 and 2,063,022 / 2,063,094
parameters). Batch 128, FP32, AdamW weight decay 0.05, 4 warmup passes then cosine to zero, EMA 0.999,
DropPath 0.10, 60 passes. PPGN peak LR 0.002 on the raw gap; SSWL peak LR 0.001 with target centering.
Deviation from the 100K runners: batch order and DropPath use a per-pass seed (42 + pass) so a resumed
run reproduces an uninterrupted one bit for bit (checked locally). 60 passes equals the 100K pass count and
the 60-pass GPT-T 500K references; exposure is 30.0 M row presentations against 6.0 M at 100K.

## Preregistered readout (development rows, fixed endpoints, P = 60)

Notation: `M(k)` is the dev MAE of the EMA after pass k. Intervals are paired row bootstrap, 2,000
resamples, seed 42, percentile 95%. One seed: claims are about curve shape and paired effect only.
Single-seed noise is not measured here; for scale, a K1 100K init-scatter study found 1.6 meV.
Thresholds below are therefore not set under 3 meV.

1. **Pair effect retained.** `E = M_candidate(60) - M_control(60)`. Retained if the CI is wholly below 0
   and `|E| >= 0.5 |E_100K|` (E_100K = -15.6 meV PPGN, -5.8 meV SSWL). Grown if `|E| >= |E_100K|`.
   Shrunk if CI below 0 but `|E| < 0.5 |E_100K|`. Gone if the CI contains 0.
2. **Late-third shape.** `L = M(40) - M(60)` per arm with CI. 100K references: PPGN matmul 7.8 meV, SSWL dual 3.3 meV.
   Hold arm: `H = M(40) - M_hold(60)`, and `A = M_hold(60) - M_anneal(60)` (the annealing benefit).
   - Not annealing-only (data/capacity not used up): `H >= 3 meV` with the CI of `M(40) - M_hold(60)` above 0.
   - Annealing-driven: `H < 1 meV` and `A >= 0.5 L`.
   - Otherwise: mixed. Report both, no scale-up claim from shape alone.
3. **Versus GPT-T at equal passes.** Same dev rows, 60-pass single GPT-T 500K models, dev MAE (meV):
   `fast_500k_s42` 101.97, total-budget `b_16x256` 100.01, `a_12x384` 100.72
   (`D:/molgap-artifacts/dev_pred_backfill_20261129/headroom_plus.json` and `experiments/pcqm_fast_engine_500k_ims_20261125/protocol.md`).
   100K ratios to GPT-T (aligned probe, 156.09 meV): PPGN 1.170, SSWL 1.215. Report `M(60)/101.97`. The
   family "keeps pace" if its ratio is at or below its 100K ratio, "closes" if it is at or below 1.10, and
   "falls behind" if above its 100K ratio. The 500K GPT-T models are not exposure-identical to our arms in
   architecture or schedule, so this is context, not a paired test.
4. **Decision.** Scale a family further only if rule 1 is retained or grown AND rule 2 is not
   annealing-only AND rule 3 is "keeps pace" or "closes". Stop a family if rule 1 is gone, or rule 2 is
   annealing-driven and rule 3 is "falls behind". Anything else is INCONCLUSIVE and releases nothing.

No rule stops a run early on a partial curve. A run always trains all 60 passes. The only interruption is
the platform wall limit, after which the same run resumes from its checkpoint (see README).

## Cost and why this size

T4 pass time at 100K (accepted runs): PPGN matmul 55.98 s, separable 46.65 s, SSWL dual 34.60 s,
single 32.37 s. Five-fold extrapolation (conservative, since dev evaluation does not grow): 280 / 233 /
173 / 162 s per pass. Arm hours at 60 passes: 4.67 / 3.88 / 2.88 / 2.70. Hold arms (20 passes): 1.56 and
0.96. Total 16.6 T4-hours in three kernels (README). Rejected: separate full-length LR-floor arms
(+7.6 h for the same readout), 100K re-runs, and a second seed (not needed for a shape decision; add only
if rule 4 lands INCONCLUSIVE and a person authorizes it).
