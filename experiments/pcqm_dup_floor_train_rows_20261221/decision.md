# Decision: duplicate-graph label floor on TRAIN rows (CPU, no training)

Outcome by the frozen rule in protocol.md (commit eddc28958, before any group was computed): **NOISE_FLOOR_CONFIRMED**.
Read it narrowly: it says duplicate-graph molecules carry a label floor that is most of C1's typical error. It does not show that
60% of the error on the other 94% of flexible molecules is label noise.

## Numbers (key B = stereo kept; rows [0,500000)+[550000,3250000), 3,199,969 parsed rows, 31 unparsable)
- 94,121 duplicate groups (201,840 molecules = 6.31% of rows); 82,019 groups have differing labels (mean label range 140 meV when differing).
  Sizes: 84,987 pairs, 7,584 triples, 923 of 4, 627 larger. No group mixes rotatable-bond bands. Dev rows [500000,550000) were skipped before parsing.
- By band (meV, 95% CI over groups, 10,000 draws): groups / of them differing / molecules / mean LOO error / mean in-sample floor / mean range

| band | groups | differing | molecules | LOO error | in-sample floor | range |
|---|---:|---:|---:|---|---|---|
| 0-2 | 36,489 | 27,862 | 79,735 | 76.0 [74.3, 77.7] | 38.8 [38.0, 39.7] | 83.3 |
| 3-4 | 35,034 | 32,324 | 74,742 | 126.6 [124.4, 128.7] | 64.9 [63.8, 66.1] | 135.4 |
| 5-7 | 20,521 | 19,804 | 43,017 | 153.1 [150.4, 155.9] | 78.2 [76.7, 79.6] | 161.4 |
| >=8 | 2,077 | 2,029 | 4,346 | 171.5 [162.2, 181.2] | 87.5 [82.8, 92.4] | 180.1 |
Sub-bands of 0-2: band 0: 24.9 floor (6,856 groups); band 1-2: 42.3 floor (29,633 groups). Share of band rows that sit in a duplicate group:
0-2 7.1%, 3-4 6.5%, 5-7 5.2%, >=8 3.7%.

## Ratio of floor to C1 error (the C1 errors are recorded numbers from experiments/pcqm_duplicate_graph_floor_20261219/result.json, B_kept; nothing recomputed)
| band | floor / C1 on ALL dev molecules (primary, decides) | floor / C1 on dev molecules IN duplicate groups (like-for-like) | LOO / C1 all dev | LOO / C1 duplicate dev |
|---|---|---|---|---|
| 3-4 | 0.698 [0.685, 0.710] (C1 93.08) | 0.464 [0.456, 0.472]; with C1's own uncertainty [0.428, 0.507] (C1 139.89) | 1.36 | 0.90 |
| 5-7 | 0.730 [0.716, 0.743] (C1 107.11) | 0.545 [0.535, 0.555]; with C1's own uncertainty [0.473, 0.643] (C1 143.37) | 1.43 | 1.07 |
Rule: both bands have far more than 300 differing groups (32,324 and 19,804); both ratios are >= 0.50 with lower CI >= 0.40 on the primary
denominator, so CONFIRMED. The band >= 8 ratio on duplicate dev molecules (1.89) rests on 5 dev molecules and is not read.

## What the result does and does not say
- The floor is a true lower bound on error for a predictor that sees only the graph (the conditional median minimises MAE). The in-sample floor is
  optimistic for the model: for a pair it is range/2, whereas a fresh draw from the same two-point-or-wider label distribution sits farther from the
  median (for a Gaussian the gap is about 29%). The LOO error is pessimistic (it is the full range for a pair). The true floor lies between.
  With LOO the ratio is above 1 against all-dev C1 and 0.90-1.07 against the duplicate-dev C1.
- Population caveat: duplicate molecules are 6.3% of rows, and the earlier run found C1 clearly worse on duplicate dev molecules (3-4: 140 vs 93;
  5-7: 143 vs 107). The all-dev ratios (0.70, 0.73) compare the floor of duplicates with the error of all molecules, which flatters the claim. The
  like-for-like ratios (0.46, 0.55) are about "half", not "60%", and the 3-4 band's interval straddles 0.50 once C1's own sampling error is included.
- The earlier INSUFFICIENT_N run (rows [0,550000) incl. dev) gave floors 73 (3-4) and 80 (5-7); here 65 and 78 on 40 times more groups.
- Not covered: near-duplicates, and whether non-duplicated molecules are as noisy as duplicated ones. Whether the C1 error on non-duplicates is also
  mostly label noise remains unmeasured.

## Registration and roles
Plan registered before the run (RML T-pcqm-dup-floor-train-rows-20261221, commit dc7f57126), outcome NO_TRAIN (a measurement; no training claim)
closure like the other NO_TRAIN diagnostics. `failure_mode` is `discriminator_missing` with no Gap effect (`effect_meV` null). Roles: rows
[0,500000) and [550000,3,250,000) of the official train table were read (labels and SMILES) for label-structure analysis, no model selection; rows
[500000,550000) (dev) not read; only the recorded dev C1 errors from the earlier tracked result were used. Tail holdout v1 (rows >= 3,250,000),
official validation and test untouched. Cost: CPU only; keys stage 110 s (4 workers), analysis 17 s; wall 127 s.
