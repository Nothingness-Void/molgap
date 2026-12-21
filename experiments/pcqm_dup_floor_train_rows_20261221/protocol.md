# Protocol: is about 60% of C1's error on flexible molecules label ambiguity? Same-graph duplicates in the TRAIN rows (CPU, no training)

Written and committed BEFORE any group, label range or floor of this experiment was computed.

## Question
Claim to settle: "about 60% of the C1 error on flexible molecules (3-7 rotatable bonds) is label ambiguity: two different DFT conformer labels
exist for the SAME 2D graph, so no 2D-only model can beat the per-graph conditional median."
experiments/pcqm_duplicate_graph_floor_20261219 measured this on rows [0,550000) (dev block included) and returned INSUFFICIENT_N (bands with
8 or more rotatable bonds had 5 dev molecules). This run uses the much larger train range and no dev row at all, so the bands 3-4 and 5-7 have
enough groups.

## Rows and hard limits
- Rows used: [0, 500000) and [550000, 3,250,000) of the OGB PCQM4Mv2 training table
  (D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz, columns smiles and homolumogap; the same file and row order the 20261219
  experiment used).
- Never touched: rows [500000, 550000) (dev gate rows; skipped before parsing, neither as groups nor as siblings), rows >= 3,250,000
  (tail holdout v1), official valid and test. The reader stops at row 3,250,000.
- The only dev information used is two sets of numbers already recorded in the tracked result of the earlier experiment
  (experiments/pcqm_duplicate_graph_floor_20261219/result.json, key B_kept, selection_bias and dev_block): C1 errors, read, not recomputed.
- CPU only. Streaming read, no full SMILES list in memory; keys stored as 64-bit blake2b hashes of the canonical SMILES. Pause if free RAM < 3 GB.

## Method (frozen)
1. Key B (same as before): RDKit canonical isomeric SMILES (stereo kept) of the raw SMILES; the 64-bit hash of it is the group id. Unparsable rows
   are dropped and counted. Group = same key, size >= 2 (groups with identical labels are kept and counted).
2. Rotatable bonds: the same SMARTS "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]", count of matches on Chem.MolFromSmiles(raw smiles). A group's band is the
   band of its first member (number of groups whose members disagree on the band is reported). Bands 0-2, 3-4, 5-7, >=8 (and 0, 1-2 as sub-rows).
3. For each group: label range (max - min); in-sample floor of a member = |y - median(all group labels)|; leave-one-out (LOO) error of a member =
   |y - median(labels of the OTHER members)|. For a pair the in-sample floor is range/2 and the LOO error is the range. The true error of a
   predictor that knows the conditional median lies between the two (in-sample is the lower, optimistic-for-the-model side).
4. Per band: groups, groups with differing labels (range > 1e-6 eV), molecules, mean LOO error per molecule, mean in-sample floor per molecule,
   mean range per group; each with a 95% bootstrap CI over groups (10,000 draws, seed 0, ratio of sums resampled by group).
5. Reach: share of ALL included training rows (parsed rows in the ranges above) that sit in a duplicate group, overall and by band.
6. C1 comparison. Denominator (primary): accepted-C1 dev MAE by band over ALL dev molecules, from the earlier result.json
   B_kept.selection_bias.c1_mae_by_band_all_dev: 3-4 = 93.0820 meV, 5-7 = 107.1149 meV (all dev 92.0052). Ratio R(band) = in-sample floor / C1 band
   error; the CI is the CI of the floor numerator (the C1 number is a fixed constant). Secondary (reported, not decisive): the C1 error on dev
   molecules that lie in duplicate groups, B_kept.dev_block c1_mae_meV: 3-4 = 139.8946 [128.2422, 151.5315], 5-7 = 143.3711 [122.7151, 166.7623];
   the ratio's CI then also draws the C1 error from a normal with sd = (hi-lo)/3.92, independent of the floor. LOO/C1 ratios are also listed (secondary).
   Population caveat: duplicate-graph molecules are 3-6% of rows and the earlier run found C1 clearly worse on them than on other molecules of the
   same band, so the all-dev denominator is the more favourable-to-the-claim reading; the duplicate-dev denominator is the like-for-like one.
   The floors here come from TRAIN rows; the C1 errors from dev rows; a population mismatch (train vs dev duplicates) is not corrected.

## Frozen decision rule (uses bands 3-4 and 5-7 only, primary denominator)
- Sample sufficiency: each of 3-4 and 5-7 needs >= 300 groups with differing labels. Otherwise INSUFFICIENT_N.
- If sufficient: NOISE_FLOOR_CONFIRMED if R >= 0.50 in BOTH bands and the lower CI bound of R is >= 0.40 in both;
  NOISE_FLOOR_REFUTED if the upper CI bound of R is < 0.40 in either band; otherwise NOISE_FLOOR_PARTIAL.
- The outcome decides nothing about training. It says whether the claim "label ambiguity explains about 60% of C1's error on 3-7 rotatable
  bond molecules" holds on duplicates, and how far it can be read beyond them.

## Scope limit (stated before computing)
Only same-graph-different-label ambiguity on molecules that have a duplicate is measured; near-duplicates and the 94-97% of molecules without a
duplicate are not covered. Duplicate molecules may be intrinsically more conformer-sensitive.
