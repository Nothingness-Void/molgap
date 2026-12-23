# Addendum 1: local seeds 45 / 46 and a frozen front swap (frozen 2026-12-23 about 21:30 JST)

Written before the Kaggle kernel finished: its pass-1 and pass-2 dev values (seeds 43 and 44) had been seen in the
startup log, no final result. `protocol.md` and its two-seed rule are unchanged.

## A. Local confirmation, seeds 45 and 46 (RTX 5060)

- Same chain and recipe: stored polar-H M2 and 35-pass M1 of the replicate lanes `polar45` / `polar46` (file hashes in
  `c1_local.py`), C1 seed 42, batch 256, 20 passes, `lambda_denoise` 0.1. Comparator: the stored polar C1 of the same
  seed (weight 0.5, eager, T4).
- **Platform differs from the comparator** (local RTX 5060, torch 2.7.1, one card, Windows) as well as the weight.
- Forward: compiled by inductor in the triton environment if a short build probe succeeds (this machine has no C++
  compiler). If it does not, seed 45 alone runs the owner's eager forward (the comparator's forward) and is labelled
  `EAGER_LOCAL`.
- Seed 46 is queued only if it is projected to finish before 00:20 JST on 12-24.
- **Own rule** (`score_local.py`; same rows, statistic and interval as `protocol.md`), over the local seeds that reach
  20 passes: `SUPPORTS` if the mean of new minus stored polar C1 is below 0, else `DOES_NOT_SUPPORT`; with one seed it
  is labelled `SINGLE_SEED`; if the interval reaches 0 it is `not proven`. A paused run is `INCOMPLETE`. No chain-time
  condition (5060 seconds are not comparable with T4 seconds). This result alone neither adopts nor overturns anything.
- **Secondary, no decision:** the mean over all four seeds 43-46 of new minus stored polar C1 (two T4 compiled, two
  local), with its interval.

## B. Frozen front swap (inference only, seeds 43 and 44, dev rows [501000, 550000))

Question: did the half-size front cause the 1.15 meV by which the stack chain trails the polar chain with a full front?
Four combinations per seed (`swap.py`): A = polar C1 + full front (own), B = polar C1 + half front, C = stack C1 + half
front (own), D = stack C1 + full front. Both fronts and both C1 files are stored; nothing is trained.

- A and C must reproduce their stored dev MAE within 0.05 meV, else no reading.
- Each C1 was trained behind its own front, so a swap also costs a mismatch. With d1 = B - A and d2 = C - D (positive
  means the half front is worse), the front effect is q = (d1 + d2) / 2 and the mismatch cost m = (d1 - d2) / 2,
  assuming the mismatch costs both C1s about equally. Means over both seeds, per molecule; G = C - A (the stored gap).
- `FRONT_LOST_IT`: d1 and d2 both above 0, the lower end of q's 95 % interval above 0, and q >= G / 2.
- `FRONT_NOT_THE_CAUSE`: the upper end of q's interval below G / 2.
- Otherwise `PARTLY_OR_UNCLEAR`.
- The result changes no verdict of any earlier record.

## Roles

As in `protocol.md`: train rows [0, 500000), dev rows [500000, 550000) scored from 501000. No tail-holdout, official
valid or test row.
