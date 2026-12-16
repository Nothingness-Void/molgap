# Protocol: front-half (2D graph -> heavy-atom distance distribution) ceiling push

Written 2026-12-11, before any arm was trained. Gates below are not edited afterwards.

## Question
Can a pure-2D front half get clearly below the accepted M1's distance error, and can any training-time-only
source of truth turn the "random" torsion choice into something a 2D model can learn?

## Roles
Train rows [0, 500000) for every 500K arm; [0, 3250000) for a later full-scale run. Dev [500000, 550000) for
scoring only, final EMA only, no checkpoint or pass picked on dev. `tail_holdout_v1`, official valid and test are
never read. Inference is pure 2D: no RDKit / Open Babel / xtb coordinates at inference.

## Metrics (`score.py`)
Pairs i<j of DFT-valid dev molecules. `lt8` = true distance < 8 A (the repo's convention so far); `all` is also
reported. Readouts from the 64-bin distribution: mode, interpolated median, mean; `value` for a continuous head.
Rotatable SPD3 valley error uses the 2026-12-11 rotdiag pair table and valley rule.

Zero-training baselines measured before this protocol was written (they are inputs, not gated results):

| model | readout | lt8 MAE | lt8 <=0.1 | valley error | all MAE |
|---|---|---:|---:|---:|---:|
| M1 500K | mode | 0.2136 | 0.7181 | 0.3238 | 0.2393 |
| M1 500K | median | 0.1850 | 0.7063 | 0.2980 | 0.2177 |
| M1 full 3.25M | mode | 0.1918 | 0.7522 | 0.2838 | 0.2172 |
| M1 full 3.25M | median | 0.1620 | 0.7356 | 0.2626 | 0.1941 |

## Screen gate (500K, wave 1)
Baseline: accepted `M1_molmean` 500K checkpoint (same data, recipe, seed 42, dual T4), median readout.
Candidate readout: median (`l1head`: its `value` head).

PASS = delta lt8 MAE <= -0.0037 A (2%) AND paired molecule-bootstrap 95% CI (10000 draws) entirely below 0.
Secondary, reported, not gating: lt8 <=0.1 share (mode vs mode), valley error, SPD>=5 MAE.
One seed: a PASS is screen evidence, not a seed-robust effect.

Arms: recycle, tri, tri_recycle, l1head, reg, distill (definitions in `arms.py`).
`distill` uses the full-data M1 as a training-only teacher, so it measures knowledge transfer from more data;
it cannot count as a way past the full-data model.
Not repeated: Gaussian soft-bin targets (run 2026-12-04, +1.7% on mae_ge4, worse downstream), capacity+triplet
13M front (2026-12-08, 1.1%).

## Reproduction test of the conformer generator (separate gate, `obabel_repro.py`)
PubChemQC built each start geometry from the InChI with Open Babel `--gen3d -addH`, then PM3, HF/STO-6G,
B3LYP/6-31G* local optimisation (Nakata, arXiv 1512.08572). Same 300 dev molecules and sp3-sp3 SPD3 pairs as
rotdiag T3 (M1 500K hit 64.3%), plus a larger random dev set for all rotatable SPD3 pairs.
- Rule learnable -> use it as extra supervision: best generator arm's valley hit exceeds M1 500K's (mode) by
  >= 10 percentage points with paired molecule-bootstrap CI above 0.
- Ceiling stands: best arm's hit <= M1's.
- Between: report; follow up only on a concrete version/setting mismatch.
Reference: two Open Babel 3.1.1 runs agree on 89.4% of valleys.

## Budget
Kaggle remaining before the 2026-12-12 09:00 JST reset: kaggle1 13.81 h, kaggle2 11.28 h, kaggle3 10.09 h.
Wave 1: one dual-T4 kernel per account (caps 11.8 / 11.0 / 9.8 h). Free quota only. Disk: <= 50 GB new
(start: D: 139 GB free, C: 66 GB free, D:/molgap-artifacts 54 GB).
