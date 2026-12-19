# Protocol: same-axis distance coupling, upper bound for the frozen C1 back (inference only, no training, no Gap labels)

Council item 2 ("Is a near/far coupling on one bond worth anything?", ruling of 2026-12-19, section 2.2). Written and committed BEFORE any bound number
of this experiment exists. Everything below is frozen; the analysis script may not change it.

## What is measured
For each molecule, one group of two atom pairs that both cross the same non-ring rotatable bridge bond. The frozen C1 back is run four times with the
two distance features replaced by the near/far conditional expectations of the frozen 500K M1 front. I = g11 - g10 - g01 + g00. The council's bound on
the change of the Gap prediction when the near/far joint law moves from the independent product to any joint law with the same margins is
|I| * max(p*q - L, U - p*q), L = max(0, p+q-1), U = min(p, q). It is an UPPER BOUND for these fixed scenarios on these molecules, not a predicted gain.
No Gap label is read for the bound. No tail-holdout row (>= 3,250,000), no official valid/test row is touched.

## Assets (sha256 verified in the job before use)
- C1 back: D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt
  sha256 845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263 (loader copied from the oracle-bands harness, with its seed-42 shape-donor patch).
- Frozen M1 front: D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt
  sha256 cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f.
- Topology: fixed 500K shards under D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed (digest checked against manifest). Labels and DFT coordinates are NOT used:
  label array replaced by zeros, positions by zeros right after loading (audit: no Gap label enters the script).
- SMILES (only the smiles column, rows < 550,000): D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz; RDKit atom order must equal the batch atom order
  (atomic numbers and bond set checked); a molecule failing the check is uncovered and counted.

## Evaluation sets (chosen now, before any number)
- TRAIN_A = source rows [400000, 420000)  (inside 500K training shard 8)
- TRAIN_B = source rows [460000, 480000)  (inside 500K training shard 9)
- DEV     = source rows [501000, 550000)  (49,000 rows; third set; NOT part of the frozen rule). The full 500000..549999 range is run for the harness check.
Training rows were seen by M1 and C1 (in-sample), so their probabilities are probably sharper than held-out; this biases the bound DOWN. Stated now as a doubt.

## Definitions
- Rotatable bond: SMARTS `[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]` (the oracle-bands / mining-20261214 definition). Band count = number of matches (bands 0, 1-2, 3-4, 5-7, >=8).
  Unparsable SMILES count as 0 rotatable bonds and are uncovered.
- Hop distance and uniqueness: shortest path in the bond graph of the batch; a pair is eligible only with EXACTLY ONE shortest path (path counted by BFS).
- Eligible pair (a, b, bridge B=(u,v)): hops h in {3,4,5,6}; the unique path contains B as an INTERIOR bond (neither a nor b lies on B; a distance from an atom on the axis
  does not depend on the torsion); h = 3: B is the centre bond; h in 4..6: B is the ONLY SMARTS-rotatable bond on the path. For h = 3 the two outer bonds are not restricted (the
  council text restricts only 4-6 hops). Sensitivity variant "strict": no other rotatable bond on the path for h = 3 either (a subset, selection redone).
- Side labels: after deleting B, the endpoint of each pair on the u side is called a, on the v side b. A group = two eligible pairs on the same B with a1 != a2 and b1 != b2
  (four distinct endpoints). Pairs of different hop length may be grouped.
- Near/far split of a pair's 64-bin M1 distribution `probs`: peaks = bins with probs >= left neighbour and probs > right neighbour (gpu.peaks_mask semantics; the overflow
  bin 63 (8.2 A) may be a peak). Take the two peaks with the highest probability (ties: lower bin first). Valley = lowest-probability bin strictly between them (first on plateaus).
  Near = bins <= valley bin (the valley bin goes to the near side); far = bins > valley bin. p = near mass. A pair is INELIGIBLE if it has < 2 peaks or
  min(p, 1-p) < 1e-6 (the conditional expectation is undefined/unstable).
- Group choice: per molecule keep the group maximising H2(p1)+H2(p2) (natural log, binary entropy of the near/far events). Tie rule: scores within 1e-5 of the best are tied.
  Ties are broken by the RDKit canonical-rank signature of the group (sorted tuple of (rank of a1, rank of b1, rank of u, rank of v) over both pairs, lexicographically smallest);
  if the tied groups still have identical signatures (graph-symmetric, indistinguishable), the molecule is SKIPPED and counted as its own coverage line (a real coverage cost).
- Scenario input: C1 consumes features = [E_p[RBF] (64), entropy, std]. For a chosen pair the first 64 columns are replaced by the CONDITIONAL expected RBF of the side
  (near: sum_{bin in near} probs_bin * rbf_table_bin / p; far likewise with 1-p); entropy and std keep their original values (they are NOT recomputed). All other pairs and
  all other inputs are untouched. Scenario 1 = near, 0 = far; g11 = both near, g10 = pair1 near / pair2 far, g01, g00. Uncovered molecules run through the same path unchanged (I = 0).
  Not used: the RBF of the conditional mean distance (C1 was trained on E[RBF], so conditional E[RBF] stays on its input manifold).
- In-job checks (assert / reported, not gates): rebuilding the original feature through the scenario path equals C1_P exactly; p*Enear + (1-p)*Efar equals the original expected
  RBF (max abs diff reported); hop length of eligible pairs equals the batch's own shortest_paths; the independent-weight prediction sum_ab w_ab g_ab minus C1_P is reported
  (size of the nonlinearity, no gate).
- Bound per molecule (meV): w = max(p*q - L, U - p*q); bound = |I| * w; uncovered molecules contribute 0; the set mean divides by ALL molecules of the set.
  Signed companion: delta* = the end of [L - pq, U - pq] with larger |delta| (ties: upper end); signed = I * delta* (can be negative). Also reported: mean I, mean |I| over covered molecules.
- Uncertainty: 95% bootstrap CI (2000 draws) over blocks of 1000 consecutive source rows, resampling the per-molecule values (zeros included).

## Controls (reported, not gates)
1. Shuffle control (CPU only): within each rotatable band, permute the (p, q) pairs among covered molecules and keep each molecule's own I; recompute the mean bound (20 permutations,
   mean +- sd). It will NOT go to zero: it only tests whether the groups with high near/far entropy are also the groups with large |I|. Beating it in the same direction is a weak
   structural signal only.
2. Wrong-axis control (GPU, same machinery): in the same molecules the pair-of-pairs is taken from two eligible pairs on DIFFERENT bridges (4 distinct endpoints, same pair
   eligibility and same entropy-sum selection and tie rule). Four scenarios, same bound formula. If the same-axis bound is not above the wrong-axis bound, the number is the back's generic
   nonlinearity, not a same-axis effect.
3. Strict variant of the group definition (above), same four scenarios.

## Frozen decision rule (all-molecule mean bound, point estimates, TRAIN_A and TRAIN_B, primary same-axis definition, meV)
- both < 1.0: STOP_BOUND_BELOW_1MEV (the single-group four-scenario version stops).
- both >= 1.0: CONTINUE_TO_LEARNED_DEPENDENCE (nothing learned is built here; report only).
- one >= 1.0 and one < 1.0: MIXED.
DEV, the wrong-axis control, the shuffle control and the strict variant do not change the verdict; they qualify it in decision.md.

## Harness check (before reading any bound number)
Run the full dev range 500000..549999 through the same batching; compare C1_P with pred_C1_P in the oracle-bands evidence
(D:/molgap-worktrees/oracle-bands-20261219/experiments/pcqm_distance_oracle_bands_500k_20261219/evidence/oracle_bands_preds.npz, read-only) per molecule. Target: max abs difference
< 5e-4 eV and the MAE computed from that file's stored truth_eV = 91.6757 +- 0.05 meV. No other Gap label path is read. If it fails the run stops and reports.

## Not done here
No unseen-scaffold slice (the training-internal rows are seen by construction), no learned dependence, no Gap training, no Kaggle/Colab/IMS job.

## Addendum 1 (written after a 600-row smoke that printed coverage counts only, before any bound number)
The smoke showed that the literal tie rule skips about a third of molecules: equivalent substituent atoms (the two ortho carbons of an aryl ring, etc.) give groups with
identical entropy sums AND identical canonical-rank signatures. The frozen rule above is unchanged and stays the primary ("same"). Added, reported, not a gate:
4. Variant "same_sym": the primary definition, but when the tied groups have identical signatures (graph-symmetric, so the C1 inputs are equivalent up to float noise) the
   group with the lowest candidate index is used instead of skipping the molecule. It shows how much of the bound the tie-skip rule hides. The verdict still uses "same".
