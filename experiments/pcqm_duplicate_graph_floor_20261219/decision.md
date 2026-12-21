# Decision: duplicate-graph label floor (rows [0,550000), CPU, no training)

Verdict by the frozen rule in protocol.md: **INSUFFICIENT_N** (key B and key A). The band >=8 has only 5 (B) or 7 (A) dev
molecules in duplicate groups, so the three-band rule cannot be applied. Judgeable bands:
the two bands with enough data (3-4 and 5-7) both sit above the AMBIGUITY line (ratio 0.62 and 0.61 for key B; 0.59 and 0.62 for key A;
lower CI bounds 0.57 and 0.53 for key B). So for 3-7 rotatable bonds, label ambiguity is at least half of C1's error on duplicate molecules.
This is a reading, not the frozen verdict.

## Numbers (key B = stereo kept, primary; meV)
- Duplicate groups: 7,581 (15,658 molecules, 2.85% of rows); 6,745 have different labels (mean label range 144 meV).
  Group sizes: 7,165 pairs, 376 triples, 24 of size 4, 16 larger. 7,559 of 7,581 groups have the identical raw OGB SMILES string.
- Key A = stereo stripped: 14,394 groups, 31,324 molecules (5.7%); 13,483 differ in label (mean range 171 meV); only 6,068 groups
  have identical raw strings, so 8,326 are stereo or atom-order variants.
- Floor MAE on dev molecules in groups (C1 error on the same molecules, ratio, 95% CI over groups):
  - band 0: 31 vs 122 (n=32, ratio 0.26)
  - 1-2: 46 vs 106 (n=724, ratio 0.43 [0.37, 0.49])
  - 3-4: 86 [77, 95] vs 140 [128, 152] (n=973, ratio 0.62 [0.57, 0.66])
  - 5-7: 88 [72, 105] vs 143 [123, 167] (n=286, ratio 0.61 [0.53, 0.69])
  - >=8: 44 vs 46 (n=5, not judgeable)
  - all: 71 [65, 77] vs 128 [120, 135] (n=2,020, ratio 0.56 [0.52, 0.59])
- Floor over all duplicated molecules in [0,550000) (key B): 0: 38, 1-2: 47, 3-4: 73 [69, 77], 5-7: 80 [75, 85], >=8: 81 [62, 103].
  The floor grows with flexibility.
- Geometry swap check (DFT sidecar, one pair per group; key B): mean absolute difference of the same atom pair's distance between
  two members, 3-hop / 4-6-hop: band 1-2: 0.08 / 0.22 A; 3-4: 0.14 / 0.35 A; 5-7: 0.18 / 0.48 A; >=8: 0.22 / 0.59 A.
  27% of 4-6-hop pairs in band 3-4 differ by more than 0.5 A (37% in 5-7). Rigid (band 0) 0.05 / 0.10 A.
  In bands 3-4 and above this is the same size as the model's own 3-hop (0.13 A) and 4-6-hop (0.29 A) error (all-molecule numbers),
  so the distance label itself changes between members of one graph by an amount comparable to the model error.
  (A median predictor would carry about half of such a difference as irreducible distance error.)

## Selection bias and caveats
- Duplicates look ordinary in size (14.0 heavy atoms vs 14.0) and rotatable-bond mix, but sit mostly next to each other:
  1,753 of 2,020 duplicated dev molecules have their sibling in the dev block, not in train. No memorisation:
  those out-of-sample pairs give ratio 0.56, the same as pairs with a train sibling (0.53).
- C1 is clearly worse on duplicated dev molecules than on other dev molecules of the same band (3-4: 140 vs 91; 5-7: 143 vs 106).
  So either duplicated molecules are inherently noisier (more conformer sensitive), or label noise raises error for them.
  Using the non-duplicated C1 error as reference, the 3-4 floor (86) would be 95% of typical total error (91); we cannot show
  that non-duplicated molecules carry the same noise, so this is an upper reading, not a measurement.
- Band >=8 has 5 dev molecules. Duplicates are 2.9% of rows and under-represent flexible molecules in dev (3-7 band: 62% of duplicated dev
  vs 67% of all dev; >=8: 0.2% vs 2.4%). The result says duplicate labels explain at least half of C1's error on 3-7 bond duplicates;
  it does not say how much of the error on the other 97% of molecules is label noise.
- Scope: only same-graph-different-label ambiguity. Stereo-stripped groups include true stereoisomers; if a predictor can see
  stereo, only key B applies, and key B agrees with key A.
- Honest consequence for the geometry route: part of what an oracle distance buys (reported true-distance gap gain 15-20 meV at 3-6 hops)
  is label geometry that two samples of the same graph do not share. A 2D readout that predicts conformer-averaged distances
  cannot beat the floor above; improving past it needs information not in the graph.

## Registration
Registered after the run on 2026-12-19; protocol.md froze the rule before any group was computed (commit ae14c8c2d).
The RML record mode is `prospective` only because the schema accepts nothing else; no RML plan existed before the run. Outcome `INCONCLUSIVE`:
the frozen rule returned INSUFFICIENT_N (the band >=8 had 5 dev molecules, fewer than 30), so the question was not decided. The bands 3-4 and 5-7 ratios (0.62 and 0.61)
are readings, not the frozen verdict. `failure_mode` is `discriminator_missing` (too few flexible duplicated dev molecules to judge); `effect_meV` is null
because the analysis measures no Gap effect. No training result is claimed. Role use: rows [0, 550000) labels read for label-structure analysis only
(development block [501000, 550000) labels and stored C1 out-of-sample predictions used for the comparison; no selection); tail holdout v1, official validation and test untouched.
Cost: CPU only, no GPU; only the canonical-key step (71 s) was timed, other wall and cpu hours are missing.
