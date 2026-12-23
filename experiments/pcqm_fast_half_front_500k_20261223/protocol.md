# End-to-end qualification of the compiled half-size front (500K; frozen 2026-12-23, before any result)

Push only after the compiled FP32 lane of `pcqm_fast_backbone_500k_20261223` (kernel
`nothingnessvoid/molgap-fast-backbone-c1-acc`) has passed its rule and the coordinator says so.

## Question

Is C1 behind a half-size front **trained** with the compiled FP32 forward still within 0.5 meV of the stored C1, and is a
full front pass at least twice as fast as the full-size front's?

## Lanes (one dual-T4 kernel, two stages each)

| Lane | Front seed | Stage `front` | Stage `c1` |
|---|---:|---|---|
| front-s42 | 42 | `front_half.py`: the recipe of the stored `half_front.pt` (`train.py --arm half`, 60 passes, batch 256, lr 1e-3, FP32, EMA, train rows [0, 500000)), compiled forward | `c1_behind_front.py`: unchanged `half_c1.py` finetune, eager FP32, stored M2_sigma015 (`00165a4e...`), seed 42, batch 256, 20 passes |
| front-s43 | 43 | same, seed 43 | same as lane 42 (C1 seed 42; only the front seed differs) |

## Differences from the stored front (`198a7d5a...6ea`, seed 42)

- Compiled forward (`torch.compile`, dynamic), which also draws dropout differently from eager.
- Tesla T4 and the Kaggle torch build instead of an RTX 5060 on Windows.
- `arms.CompactTGTNet` hardcodes backbone seed 42; the launcher reseeds with the lane's seed (seed 42 bit-identical to
  the stored recipe; seed 43 changes 149 of 233 backbone tensors, the rest are constant initialisations).
- Dev distance metrics are computed every pass instead of every 10th (no weight depends on them).
- Seed 43 has no eager half-front counterpart.

## Rules (`score.py`; dev rows [501000, 550000); delta = lane minus stored C1, 92.005 meV; K=1, final EMA)

- **Primary:** front-s42 delta <= +0.5 meV (point estimate, the user's adoption rule) is **PASS**, else **FAIL**. The
  `block_bootstrap_widest` 95 % interval (blocks 500, 1000, 2000) is reported beside it.
- **Two-lane mean:** the mean of the two lanes' MAE deltas (not the MAE of averaged predictions) <= +0.5 meV is PASS,
  else FAIL; same interval. It is reported beside the primary and does not override it.
- Report only: each lane against C1 behind the stored eager half front (91.549). The half front started 0.456 meV better
  than the stored C1, so the primary can pass while the compiled front is up to about 0.96 meV worse than the eager one.
- **Speed:** per lane, median `pass_seconds` of stage `front` (train, dev metrics of the EMA weights, checkpoint) against
  327.44 s of the full-size front (seed 42 lane of `pcqm_indep_m1_front_500k_20261221`, T4, dual kernel). **MET** if the
  ratio is >= 2.0 in both lanes and median `train_seconds` (against 302.19 s) is too; **MET_ONLY_WITH_EVAL_DIFFERENCE** if
  only the full-pass ratio is; else **NOT_MET**. The full-size front evaluated live and EMA weights each pass (25.02 s),
  so the two evaluations are not the same work.
- A lane without 60 front passes and 20 C1 passes is INCOMPLETE (resume, do not judge). A non-finite loss stops it:
  INCONCLUSIVE. No early stop, no snapshot choice from curves.

## Limits, stated before the run

The intervals cover dev-row sampling only. One run per seed. Both lanes share a kernel, so pass times include host contention.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000, official valid or test is
read. Inference is pure 2D.

## Checks before the push (`smoke.py`, local RTX 5060, triton venv)

Seed initialisation; compiled front with dev evaluation, pause and resume; compiled dev metrics against the eager model
on the same weights; the C1 launcher behind that front to its finalize files.

## Cost

About 5.3 h per lane (front 2.7 h, C1 2.5 h), lanes in parallel; wall cap 8 h. A paused lane resumes (stage files listed in
`arm.json`).
