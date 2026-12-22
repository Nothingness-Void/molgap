# Protocol: 253-bin against 64-bin front, second front seed (500K, Colab)

Registered 2026-12-22 before any run. The user asked for a package that another person runs on Colab. The thresholds are
Claude's draft; they copy the seed-pair rule of `pcqm_finebin_paired_500k_20261222`.

## Question

All 253-bin backs so far use one front (seed 42). Does the gain hold behind the second front?

## Arms (nothing else may differ)

| Arm | Frozen front (60 passes, seed 43, trained on one Kaggle T4 pair) | Back |
|---|---|---|
| fine | 253 bins, sha256 `9024144b...` | accepted M2 start, seed 42, 20 passes, batch 256, fp32, final EMA |
| base | 64 bins, sha256 `a1904a6f...` | same |

Both fronts load through the same wrapper; the 253-bin output is summed to 64 bins. Both arms must run on the same GPU model
and torch version, or the pair is INVALID. `run_pair.py` stops when the GPU or torch version changes.

## Score and rule

Dev rows [501000, 550000), K=1, final EMA, 253 bins minus 64 bins, paired, `molgap.router.block_bootstrap_widest`, 95%.

- PASS: delta <= -0.8 meV and the interval ends below 0.
- ABANDON: delta > -0.4 meV.
- GREY: anything else.

## Limits known in advance

- One more front pair, one back seed. PASS means that the gain appeared behind two front pairs, not that its size is known.
- The distance error of both fronts was seen before registration (below 8 A, median: 0.1718 against 0.1840). Their gap error was not.
- The front-seed-42 pair (-1.270 meV) is reported beside it and does not enter the verdict.
- Dev rows were used many times. The package holds training rows [0, 500000) and dev rows [500000, 550000) only: no tail,
  official valid or test row.
