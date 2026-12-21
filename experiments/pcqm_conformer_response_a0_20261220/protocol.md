# Protocol (frozen before any model is fitted): A0, where the conformer change happens

Date 2026-12-20. CPU only (at most 4 threads, 2 h wall, stop if free RAM < 3 GB). No GPU, no Kaggle, Colab or IMS.
Spec: research report "构象响应与系列偏差复核", section 2. This file is committed before any model fit.

## Question (one)
Given the size of a geometry change between two conformers of the same graph and its topological hop, does knowing WHERE
(the local chemical environment of the changed atom pairs) the change happens lower the cross-scaffold signed Delta-Gap error?

## Data and roles
- Training rows [0,500000) of PCQM4Mv2 only. The development block [500000,550000), tail rows (>= 3,250,000), official validation and test
  are never opened. CSV is read with islice to exactly 500,000 rows. DFT geometry: sidecar `dft_sidecar_500k_v3_20261121`, shards 0000-0009 only.
- Labels read: Gap (column homolumogap) of rows [0,500000), to build signed differences. No model scores, no checkpoint is used.

## Groups
- Key: RDKit canonical SMILES with stereo kept (`Chem.MolToSmiles(mol)`), same as the duplicate-graph audit (key B). Rebuilt on [0,500000) only.
- A group needs >= 2 members that share the identical raw SMILES string (so atom order is identical and atom i of one member is atom i of the
  other). Members with another raw string are dropped from the group (count reported). A member needs a valid sidecar entry (valid flag, finite
  coordinates, atom count equal to the RDKit atom count); invalid members are dropped (count reported).
- Effective group: >= 2 remaining members whose Gap labels differ by more than 1e-6 eV. All unordered member pairs of an effective group are used,
  each group has total weight 1 (pair weight 1/number of pairs in the group, so duplicates are averaged inside a group and every group counts once).
- Reported counts: key-B groups (any raw string), groups with identical raw string, groups with differing labels, effective groups, pairs,
  independent scaffolds, permutable groups. The report's 6,432 (raw-string groups, first 500K) is also recomputed; the audit's 7,581 / 2,020
  counted rows [0,550000) and dev members, so the numbers differ by definition.

## Target and features
- Target: signed dGap(a,b) = gap_b - gap_a (eV) for the unordered member pair (a,b), a before b in row order.
- Geometry: DFT heavy-atom coordinates of each member. d_m(p) = distance of atom pair p in member m. Hop = RDKit topological distance.
- Member descriptor S(m) = sums over atom pairs of the two basis values phi1 = d, phi2 = d^2 (Angstrom), per cell. A pair row is S(b) - S(a)
  (so the model is antisymmetric under swap and consistent around cycles in a group; there is no intercept).
- Cells: (C7) 7 hop classes 1,2,3,4,5,6,>=7. (H) hop 3,4,5,6 (subset of C7). (E3) hop-3 environments. (E46) hop 4-6 environments.
  Atom class (8): aromatic C, non-aromatic sp2 C, sp3/sp C, aromatic N, other N, O, S, other. Position of a pair = (hop, unordered pair of
  canonical symmetry ranks `CanonicalRankAtoms(breakTies=False)`); pairs of one position are merged (symmetry-equivalent merge) and share one environment.
  E3 environment = unordered atom-class pair x (central bond of the RDKit shortest path is rotatable: SMARTS `[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]`, or not).
  E46 environment = unordered atom-class pair x (number of rotatable bonds on the RDKit shortest path: 0, 1, 2+). Hop count is part of the cell only through
  the E3 / E46 split (the H columns carry the hop effect separately).
- Within a position the member value is the mean over its pairs times the position multiplicity, so the unshuffled sum equals the plain sum over pairs.

## Six frozen readouts (same outer folds, same weights)
1. ZERO: predict 0.
2. C7: columns C7 x {phi1, phi2} (14).
3. HOP: columns H x {phi1, phi2} (8).
4. E3: C7 columns + E3 cells x {phi1, phi2}.
5. E3+E46 (primary candidate): C7 + E3 + E46 cells.
6. SHUF: readout 5 with E3/E46 positions shuffled (below). Same columns, same parameter count.

Fit (readouts 2-6): ridge-penalised weighted L1 regression (IRLS, 8 iterations from the ridge L2 start, residual floor 2 meV), columns scaled by their
weighted rms on the training folds (no centering), penalty lambda from the fixed grid {1e1,1e2,1e3,1e4,1e5,1e6,1e7} chosen by 4-fold group-and-scaffold
inner cross-validation inside the training folds (group MAE). Large lambda tends to zero, so every readout can fall back to readout 1.

## Folds
5 outer folds by scaffold. Scaffold key: Bemis-Murcko scaffold SMILES of the graph (stereo ignored); acyclic molecules use the generic heavy-atom
skeleton SMILES of the whole molecule as their 2D framework key (own group per skeleton). Groups never split across folds; scaffold clusters are
assigned greedily (largest first, ties by key) to the lightest fold. Inner folds are built the same way inside the training part.

## Strongest conventional baseline
Per outer fold, among readouts 1-4 the one with the lowest inner-CV group MAE on that fold's TRAINING part is the baseline for that fold
(the outer fold is never used to pick it). Out-of-fold predictions are pooled; per-group errors = mean absolute error over its pairs.

## Shuffle control (readout 6)
For each group, one common permutation per hop count h in {3,4,5,6} acts on the positions of hop h: position p receives the distance values
of position pi(p), the environment labels stay. The same permutation is used for every member (antisymmetry and cycle consistency hold).
A group is PERMUTABLE if some hop count in 3..6 has positions with >= 2 distinct environment labels (counted after the symmetry merge); a draw is
redrawn (up to 20 times) until the environment assignment changes. Non-permutable groups equal the true model by construction. 5 independent
draws (seeds 0-4); the model is refit on shuffled training folds and scored on shuffled test folds; the per-group shuffled error is the mean over the draws.

## Statistics
Scaffold-block bootstrap (resample scaffold clusters of effective groups with replacement, 5,000 draws, seed 20261220); the statistic is the ratio
sum(group error difference)/number of groups. 95% interval = 2.5 and 97.5 percentiles. Differences are candidate minus comparator (negative is better).
All MAE are in meV.

## Verdict rule (frozen, in this order)
1. INSUFFICIENT_N: fewer than 200 effective groups or fewer than 50 independent scaffolds. The same two thresholds apply to the permutable subset
   (INSUFFICIENT_N_PERMUTABLE: the main comparison is still reported but no position claim is made).
2. STOP_NOT_ABOVE_ZERO: the paired difference readout 5 minus readout 1 (zero), or readout 5 minus readout 3 (hop-only), has an upper 95% bound >= 0.
3. STOP_NO_POSITION_EFFECT: on the permutable groups readout 5 minus readout 6 has an upper 95% bound >= 0.
4. STOP_BELOW_MARGIN: the MAE of readout 5 is not at least 10% below the MAE of the per-fold strongest baseline, or the upper bound of the paired difference is >= 0
   (this clause only completes the rule; the task text names no label for it).
5. PASS_A0: none of the above.

## Reported but not decisive
Signed differences do not fix absolute Gap: adding one constant to all conformer labels of a graph leaves every dGap unchanged, so a pass says the
sensitivity can be learned across scaffolds, not where the absolute Gap sits. Groups are selected on label difference (label-dependent selection at group
level, by the task spec), so the zero predictor is not a free-floating baseline. Also reported: per-readout MAE with intervals, chosen baseline per fold, mean
chosen lambda, the readout-5 versus readout-6 difference on all groups, MAE by hop-3 geometry change size terciles, and the counts above.

## Amendments
Implementation-only fixes found before any fit are listed here and committed before the fit; none may touch the verdict rule.
