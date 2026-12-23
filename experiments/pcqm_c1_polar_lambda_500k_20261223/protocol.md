# C1 denoising weight 0.1 on the polar-H chain (500K; frozen 2026-12-23, before any result)

## Question

The stored polar-H C1 (weight 0.5) scored 89.752 (seed 43) and 91.000 (seed 44) meV on dev. Lowering the weight to 0.1
gave -0.48 meV [-0.88, -0.06] on the heavy-atom chain (one seed) and was closed under an old -1.0 meV threshold
(`pcqm_c1_lambda_denoise_500k_20261219`). Does the same change lower the error of the polar-H chain?
Reopen reasons: (1) the user's adoption rule is now "total chain time not longer and error lower, no minimum size";
(2) the weight was never tried with polar-H nodes. Adverse prior: switching only that coefficient over time gave
-0.01 meV (`pcqm_c1_aux_timing_500k_20261220`).

## Lanes (one dual-T4 kernel, `nothingnessvoid`, one C1 stage per card)

| Lane | Polar lane of the replicate | M1 (35 passes) sha256 | M2 sha256 |
|---|---|---|---|
| polar-s43 | `polar` | `2f560c60...` | `c819cdbf...` |
| polar-s44 | `polar44` | `2f77e4b1...` | `ae258a71...` |

- Only C1 trains: `exrbf_train.py` arm C1_exrbf_frozen, seed 42, batch 256, 20 passes, FP32, `lambda_denoise` 0.1
  (`c1_polar_lambda.py`), compiled forward (`fast_run.py --compile`).
- Data: fixed 500K, its DFT sidecar, polar-H overlay `85accf49...` (653,965 H nodes on train rows, 77,326 on dev rows,
  asserted before the first pass). C1 predicts from 2D input only.

## Rule (`score.py`; dev rows [501000, 550000), K=1, final EMA)

- **Primary:** per-molecule |error|, new C1 minus the stored polar C1 of the same seed, averaged over the two seeds.
  **ADOPT** if the point estimate is below 0 **and** the mean chain time (stored M2 and M1 pass seconds plus C1 pass
  seconds) is not longer than the stored polar chain's; else **DO_NOT_ADOPT**. No minimum size. The
  `block_bootstrap_widest` 95 % interval is reported; if it reaches 0 the gain is written as **not proven**.
- ADOPT means: use this C1 recipe (weight 0.1, compiled) on the polar-H chain. It does not make polar H the default,
  and it says nothing about the heavy-atom chain or full scale.
- Reported beside it, no decision: per seed; new minus the replicate's heavy lanes; new minus the stored C1 (92.005).
  Flags `SEED_NOT_BELOW`, `NOT_BELOW_HEAVY`, `NOT_BELOW_STORED_92`; a flagged ADOPT is not applied automatically.
- A lane without 20 passes is INCOMPLETE: resume, do not judge. A non-finite loss stops it: INCONCLUSIVE. Fixed
  endpoint only; no early stop and no snapshot choice from curves.
- `pcqm_polar_h_replicate_500k_20261216` stays **NOT REPLICATED** under its own rule.

## Limits, stated before the run

- **Two changes against the comparator, not one:** weight 0.5 -> 0.1 and eager -> compiled. Compile alone measured
  +0.16 meV [-0.29, +0.59] (`pcqm_fast_backbone_500k_20261223`, seed 42, heavy atoms), with different dropout draws.
  A delta cannot be assigned to the weight alone. Eager C1 does not fit the remaining quota (stored polar C1: about
  525 s per pass, 2.9 h).
- Because the new run is compiled, the time condition is met by the compile, not by the weight.
- Two seeds of the chain; C1 seed 42 only. The interval covers dev-row sampling, not init or kernel noise.
- The comparators ran in other kernels and accounts. Dev rows have been read many times in this project.
- No sel-row inference in this experiment.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000 (tail holdout), no official
valid or test row is read or uploaded. Uploaded: the two M1 weight files, as a private dataset.

## Cost and resume

kaggle1 (`nothingnessvoid`), 3.24 h left before the 12-26 refresh, wall cap 3.1 h. Estimate (not measured): 20 passes
of about 370 s plus compile and data build, about 2.4 h per lane. A paused lane resumes by adding
`"kernel": "nothingnessvoid/molgap-c1-polar-lambda-500k"` to `resume` in both `arm.json`, committing and pushing again
(after the refresh if the quota left is too small).

## Checks before the push

- CPU: weight hashes of the four stored M1 / M2 files equal those in the stored polar C1 records; `score.py --step
  check` reproduces 89.752 and 91.000.
- Local RTX 5060, `smoke.py c1` (batch 64, 2048 / 512 rows): uninterrupted and paused + resumed.
- **Not checked locally:** inductor code generation of C1 (no C++ compiler). It ran on Kaggle T4 for C1 with a full
  front without H (`pcqm_fast_backbone_500k_20261223`) and for C1 with H behind a half front (stack run); this
  combination has not.
