# Protocol: how much of the 3-hop / 4-6-hop error is irreducible label ambiguity? (CPU, rows [0,550000) only)

Written and committed BEFORE any duplicate group or label dispersion was computed. No tail holdout row (>= 3,250,000),
no official valid/test is read. Rows [0,550000) of the OGB PCQM4Mv2 training table only; labels are used for label-structure
analysis, not for model selection.

## Question
If two molecules in the data have the SAME 2D graph but different Gap labels, no 2D predictor can score both.
How big is that unavoidable error, compared with C1 K=1's error on the same molecules?

## Method (frozen)
1. Read rows [0,550000) of D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz (smiles, homolumogap).
2. Key A (stereo-stripped): RDKit canonical SMILES with isomericSmiles=False. Key B (stereo-kept): canonical isomeric SMILES.
   Unparsable SMILES are dropped and counted. Also record whether the raw OGB SMILES strings of a group are identical.
3. Group = same key, size >= 2. Groups where all labels are exactly equal are kept (they contribute dispersion 0) and counted.
   "Duplicate groups with differing labels" is also reported.
4. Dispersion of a molecule = |y - median(group labels)| (for a pair: |y1-y2|/2). Floor MAE = mean of dispersion over
   molecules. Valid lower bound for any deterministic predictor of the graph (the median minimises mean absolute error).
5. Rotatable bonds: SMARTS "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]", count of substructure matches on Chem.MolFromSmiles(raw smiles),
   same as mining-20261214/mine_errors.py. Bands 0 / 1-2 / 3-4 / 5-7 / >=8.
6. Floor by band, with 95% bootstrap CI over groups (2000 draws, seed 0).
7. C1 comparison: C1 K=1 out-of-sample predictions on dev block [501000,550000) from
   D:/molgap-worktrees/oracle-bands-20261219/.../evidence/oracle_bands_preds.npz (pred_C1_P, truth_eV). Only dev molecules in
   groups. Floor for a dev molecule uses the whole group within [0,550000). No in-sample prediction is used.
   Ratio R(band) = mean floor / mean C1 MAE on the same dev molecules. Bootstrap CI over groups (a group is drawn with all its
   dev members).
8. Selection bias: compare duplicated molecules with the rest (heavy atoms, rotatable bonds, label mean, C1 dev error on
   duplicated dev molecules vs all dev molecules).
9. Swap check (cheap, if sidecar loads): for groups with >= 1 pair of members that have DFT coordinates, map atoms by RDKit
   substructure match (identical raw SMILES: identity order), compute topological hop matrix, and report mean absolute
   difference of pair distances between members for 3-hop and 4-6-hop pairs, by rotatable band.

## Primary key and verdict rule (frozen)
Primary = stereo-kept key B (valid for every predictor, also those that see chirality). Key A is reported alongside.
Verdict uses the ratio R in the three bands 3-4, 5-7, >=8 on the dev molecules of key B:
- all three R >= 0.50 -> AMBIGUITY_DOMINATED
- all three R <  0.25 -> MODEL_ERROR_DOMINATED
- otherwise -> MIXED
A band with fewer than 30 dev molecules cannot be judged: if any of the three bands has < 30 dev molecules the verdict is
INSUFFICIENT_N (and the point estimates and the pooled 3+ band are still reported, pooled not used for the verdict).
The same rule is also evaluated on key A and reported; if the two keys disagree, that is stated and the primary stands.
The verdict decides nothing about training; it only measures how much of the error is irreducible.

## Scope limit (stated before computing)
Only same-graph-different-label ambiguity is measured. Duplicates are small, common molecules (likely few rotatable bonds),
so the floor in the flexible bands is estimated on few molecules and may not generalise to the unique flexible molecules that
dominate the 3-7 rotatable-bond error. A low floor there does not prove model error is the whole story; it only says
duplicate labels cannot explain it. Near-duplicates (different graph, same conformational space) are not covered.
