# 253-bin fronts at 35 passes, four fronts (500K, Kaggle dual T4)

Frozen 2026-12-22 before any training. The user asked for more training to run in parallel on Kaggle. No tail (row 3,250,000 and above),
official valid or test row is read. Inference is pure 2D. One model at inference, no ensemble.

## Question

Two small single-model gains were seen apart: a 253-bin front (-1.27, -1.09 meV; one 60-pass front) and a 35-pass front (-0.49 meV, interval
touches 0). Does a 253-bin front still beat a 64-bin front when both train for 35 passes, over four front seeds?

## Runs

Four lanes on two kernels. Each lane: stage A front (253 bins, 35 passes, init seed S), then C1 (20 passes, seed 42) behind it on two M2 backs.
The controls exist: the eight C1 models of `pcqm_indep_m1_front_500k_20261221` (64 bins; same accounts, T4s, seeds, M2 files and passes).

| Lane | Account | Front seed | Stage B | Stage C | Control |
|---|---|---|---|---|---|
| g42 | nothingnessvoid | 42 | m2s43 | m2s44 | f42 |
| g43 | nothingnessvoid | 43 | m2s43 | m2s44 | f43 |
| g44 | nvoid912 | 44 | m2s44 | m2s45 | f44 |
| g45 | nvoid912 | 45 | m2s44 | m2s45 | f45 |

Only the front head (253 or 64 classes) and its trainer file differ. The back always reads 64 bins.

## Rule (Claude's draft; dev rows [501000, 550000), K=1 final EMA, no checkpoint picked)

Delta = 253-bin minus 64-bin absolute error in the same cell; mean over the 8 cells; `molgap.router.block_bootstrap_widest`.

- VALID: 35 front passes and 20 back passes in every cell, fronts unchanged by the back stage, four different front hashes, controls reproduce
  their stored MAE. Otherwise INVALID, or INCOMPLETE if a lane paused (resume, do not judge).
- PASS: mean <= -0.8 meV, interval upper end < 0, and at least 3 of 4 fronts (mean of their two cells) negative.
- ABANDON: mean > -0.4 meV. GREY: anything else.

Report only: the spread over the four fronts; the 253-bin cells against the accepted 60-pass 64-bin front on the same M2 (combined gain; one
control front); K=8.

## Limits

500K rows only. The two cells of a front share it, so there are four independent fronts, not eight. The row interval does not
cover front-seed noise; the per-front table shows it. The controls ran the day before, so Kaggle image changes are possible.

## Amendment (2026-12-22, before any result was read)

The user cancelled the second kernel (nvoid912, fronts 44 and 45), judging two front seeds enough. The run is now lanes g42 and g43:
4 cells, 2 independent fronts. Rule change: PASS needs mean <= -0.8 meV, interval upper end < 0 and BOTH fronts negative.
ABANDON (mean > -0.4) and GREY are unchanged. Front hashes: the two must differ. Partial outputs of g44 and g45 are not scored.
