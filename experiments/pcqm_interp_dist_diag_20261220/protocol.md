# Protocol: does the frozen C1 back respond to partly improved distances? (inference only, 500K, pre-registered)

Written and committed BEFORE any result of this experiment was read. No training. No protected role is read.

## Question
The accepted back C1 reads the front M1's expected pair distances. Its dev Gap MAE is 92.005 meV with the predicted input and 64.767 meV when
the oracle-bands experiment replaced the whole input by true DFT distances. What does C1 score when its input is a mix of the two, with weight
q on the truth, q in {0, 0.25, 0.5, 1}? If C1 gains little at q = 0.25, a back trained on interpolated inputs has no gradient to exploit and the
interpolation-training idea is closed before any training.

## Assets (same as experiments/pcqm_distance_oracle_bands_500k_20261219; nothing rebuilt)
C1 final_ema (sha256 845b624a...c63), M1 front (sha256 cf926dfe...1bd), DFT dev sidecar rows 500000..549999, loaders and batch order of
oracle_bands.py (batch 256, size sorted, K = 1: one deterministic M1 probability vector per pair, no sampling). Code: `qsweep.py` is
`oracle_bands.py` reduced to C1 plus the mix. Tail holdout (rows >= 3,250,000), official valid and test: never read.

## Representation level of the mix
C1 does not read a distance number. For every real heavy-atom pair it reads a 66-vector: the 64-centre RBF of the front's probabilities
(expected RBF), the normalised entropy and the std. The oracle experiment substituted at this level: its "true distance" input is the
66-vector [RBF(d_true) (d clamped to 8.5 A), entropy 0, std 0] (`C1_T_all`, 64.767 meV on 49,000 rows).
Primary mix (frozen, decides): feature level, `x_q = (1-q)*x_pred + q*x_true` on every pair of every molecule with DFT coordinates; q = 0 is
exactly the normal C1 input and q = 1 is exactly `C1_T_all`. The three dev molecules without DFT coordinates keep the predicted input (as in the oracle).
Secondary mixes (reported, never decide), clearly different objects:
- distance level `D_q` (q in 0, 0.25, 0.5): RBF of `(1-q)*d_expected + q*d_true`, with the predicted entropy and std scaled by (1-q). `D_0` is not
  the normal input (RBF of the expected distance is not the expected RBF); read `D_q` against `D_0`, not against `F_0`.
- per hop band `F_q,band` (band = 1-2, 3, 4-6, >6 hops, q in 0.25, 0.5, 1): the feature mix applied only to pairs in that band, the rest predicted.
  `F_1,band` repeats the oracle's `C1_T_h12/h3/h46/h7p` (recovery 0.99, 16.07, 18.58, 0.77 meV on 49,000 rows).

## Rows and metric
Dev rows [500000, 550000) are all computed (50,000, reproduction check against the 91.676 reference); every number below is on rows
[501000, 550000) (49,000, the 1000-row gap to the last training row), per-row |pred - label| in meV, mean over rows.

## Implementation gate G0 (pipeline correct; checked first)
Recorded oracle values on the 49,000 rows (oracle-bands result.json, dev49000_501000): C1_P 92.00516, C1_T_all 64.76722.
- q = 0 MAE within 0.10 meV of 92.00516, and
- q = 1 MAE within 0.50 meV of 64.76722.
If either fails: outcome INVALID_PIPELINE; stop; report why; q = 0.25 and 0.5 are not interpreted. (Differences can only come from device
float round-off, since the loaders, checkpoints and rows are identical; the 0.10 meV band is the registered tolerance.)

## Decision rule (only if G0 passes)
D1 = MAE(q=0) - MAE(q=1) (about 27 meV expected), D25 = MAE(q=0) - MAE(q=0.25), D50 = MAE(q=0) - MAE(q=0.5), all feature level, all pairs.
- KILL_INTERPOLATION if D25 < 0.15 * D1 (point estimate; about 4 meV): the frozen back is insensitive to partly improved distances.
- PROCEED_TO_TRAINING_ARMS otherwise. This only says that interpolation training arms may be prepared; it is not an improvement claim.
Reported with it: D25, D50, D1 with a row-level paired bootstrap 95% interval (10,000 resamples, seed 0, the same resamples for all
contrasts), the ratios D25/D1 and D50/D1 with intervals, and the curve shape (linear if both ratios are within 0.05 of 0.25 and 0.5; otherwise concave
(early gain) if D25/D1 > 0.25, else convex (late gain)). The interval does not change the outcome.

## Device and limits
The local card is shared with desktop apps (about 6.1 GB of 8.15 GB used). GPU only if at least 2.5 GB is free at start; otherwise CPU with at most
8 torch threads, batch 256, num_workers 0, fp32. Watchdog: stop if VRAM > 7.2 GB or free RAM < 3 GB. A first smoke run on 512 rows checks for
crashes and prints nothing that is scored. If the CPU run would exceed 3 hours the per-hop-band arms (descriptive only) are dropped by
`--skip-bands`; the decision arms are never dropped.

## Not claimed
This is a sensitivity test of a frozen back on an off-distribution input (C1 never saw entropy 0 / std 0 rows). It does not say a back trained on
mixed inputs improves, nor that any front can reach the mixed distances. Registered as an inference-only diagnostic; no RML closure claim unless
`check --frozen` passes.
