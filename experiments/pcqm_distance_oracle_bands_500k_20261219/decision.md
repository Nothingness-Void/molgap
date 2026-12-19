# Decision: distance-oracle bands (500K, inference only)

Numbers: `result.json`, per-molecule predictions `evidence/oracle_bands_preds.npz`, code `oracle_bands.py` + `analyze.py`.
Dev rows [500000, 550000) only; tail holdout and official sets were not read. Local RTX 5060, fp32, scheduler jobs
1219-145853-oracle-bands-full (final; 289 s, peak VRAM 0.41 GB). Weight hashes are in `result.json` (`meta.shas`).

## Harness check (all pass, 50,000 rows)
C1 predicted input 91.676 meV (ref 91.676), M2 oracle 56.931 (ref 56.931), M3 K=1 mode input 93.571 (ref 93.571).

## Numbers (rows [501000, 550000), 49,000 rows; MAE meV; the 50,000-row table is in result.json and differs by < 0.35)
| input | all | rot 0 | 1-2 | 3-4 | 5-7 | >=8 |
|---|---:|---:|---:|---:|---:|---:|
| rows | 49,000 | 1,938 | 13,100 | 19,904 | 12,858 | 1,200 |
| C1 predicted (C1_P) | 92.005 | 74.98 | 74.73 | 93.08 | 107.11 | 128.35 |
| C1, true distance on all pairs | 64.767 | 67.57 | 56.92 | 62.80 | 72.50 | 95.70 |
| C1, true on 1-3 hop pairs | 74.998 | 68.73 | 62.26 | 74.91 | 86.32 | 104.41 |
| C1, true on >3 hop pairs | 74.494 | 72.18 | 64.56 | 73.06 | 83.80 | 110.87 |
| C1, 64-bin centres on all pairs | 64.562 | 67.19 | 56.70 | 62.40 | 72.48 | 97.08 |
| M2 oracle, true on all pairs | 57.098 | 71.23 | 54.52 | 55.52 | 58.91 | 69.11 |
| M3 predicted (K=1 mode) | 93.888 | 77.24 | 77.02 | 95.71 | 107.08 | 133.27 |
| M3, true on 1-3 / >3 hops | 84.834 / 73.711 | | | | | |

Recovery (MAE of the predicted input minus MAE with true distances on that part; block-bootstrap 95% in result.json):
| part | C1 | M3 | M2 (off-distribution base M2_Pexp 139.95) |
|---|---:|---:|---:|
| all pairs | 27.24 | 27.32 | 82.85 |
| 1-3 hops (R_near) | 17.01 [14.9, 19.5] | 9.05 [7.9, 10.4] | 55.81 |
| >3 hops (R_far) | 17.51 [14.9, 20.7] | 20.18 [17.9, 22.8] | 28.05 |
Quantisation (T_all minus Q_all): C1 -0.20, M3 -0.09, M2 +0.68 meV, so the 64-bin grid costs < 0.7 meV.

Where inside the near/far split (C1, recovery meV): 1-2 hops 0.99, 3 hops 16.07, 4-6 hops 18.58, >6 hops 0.77.
M1 expected-distance error (A): 1 hop 0.035, 2 hops 0.031, 3 hops 0.131, 4-6 hops 0.286, >6 hops 0.748 (rises with rotatable bonds: 3 hops 0.065 at 0 bonds to 0.203 at >=8).
Rotatable bands: C1 recovery with true distances on all pairs is 7.4 (rot 0), 17.8, 30.3, 34.6, 32.7 (>=8); the gap is flexible molecules.
Controls (post-hoc, C1): predicted RBF with entropy/std zeroed gives -2.9 meV (no gain), so the gain is the distance value, not a "certain" flag.
True RBF with predicted entropy/std kept recovers 31.7 on all pairs (4.4 more than zeroed): the uncertainty features carry information.

## Frozen rule, literal result (this is the branch that applies)
R_near(C1) 17.0 >= 10 and R_near(M2) 55.8 >= 10 -> branch **NEAR_RANGE_MISSING (triplet-front route first)**; far condition false.
The protocol has no clause that voids the M2 confirmer, so the literal branch stands. The ruling on how far to trust it is left to the Opus adjudicator.

## Facts the adjudicator should weigh (not rulings)
1. The M2 base is off-distribution: M2 fed M1 expected distances scores 140 meV (worse than C1), so part of its "recovery" repairs an input it
   never saw in training. M3 (post-hoc, trained on M1 samples, reproduces 93.571) gives R_near = 9.05 (< 10) and R_far = 20.2 (> 2 x 9.05); with C1 + M3 neither
   condition holds (mixed).
2. C1 alone splits evenly (17.0 vs 17.5); near and far overlap (17.0 + 17.5 > 27.2 together).
3. Inside the split (C1): 1-2 hops recover 0.99 meV (M1 error there is 0.03 A), 3 hops 16.07, 4-6 hops 18.58, >6 hops 0.77. The 3-hop M1 error
   grows from 0.065 A (0 rotatable bonds) to 0.203 A (>=8).
4. True distances on all pairs close 27.2 of the 34.9 meV gap between C1 and the M2 oracle (about 78%); the other ~7.7 meV is the C1 back itself
   (C1 with true input 64.8 vs M2 57.1).

## Doubts
- C1 never saw one-hot inputs, so true-distance inputs are off-distribution for it (it still reaches 64.8 vs 57.1 for the M2 oracle).
- The frozen rule is applied exactly as written; M3, the control splits (1-2/3/4-6/>6 hops, Tk, Z) were added after seeing the first pass
  (which had C1 and M2 only) and are labeled post-hoc. The first pass gave the same C1/M2 numbers.
- Parent code needed one patch in the script only (not in shared code): `construct_family_model(None, None)` fails since commit 3d2333038 (backbone
  init now reads `recipe.seed`); the script passes seed 42, and weights are overwritten by a strict state-dict load.
- One dev SMILES does not parse in RDKit (counted as 0 rotatable bonds, as in the mining scripts).
- RML trajectory/closure not written; no claim of RML closure.

## Registration
Registered after the run on 2026-12-19; protocol.md froze the rule before any number (commit 23100ffe3, before the first result was read).
The RML record mode is `prospective` only because the schema accepts nothing else; no RML plan existed before the run. The record is the
inference-only diagnostic outcome `NO_TRAIN` (no training, no promotion, no budget decision) and carries the literal branch above as its
scientific status. This paragraph supersedes the last Doubts line ("RML trajectory/closure not written"). Role use: development consumed
(rows [501000, 550000)); tail holdout v1, official validation and test untouched.
