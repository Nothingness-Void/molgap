# Protocol: do the two directional readings of an atom pair help allocate probability between the near and far distance peaks? (P0, pre-registered)

Written and committed BEFORE any result of this experiment was read. Source: council ruling
`D:/molgap-artifacts/paper-council-geometry-20261219/科研法庭终裁_距离峰与同轴联动.md`, section 二, first item. Pure 2D inference, no training of any
backbone, no Kaggle/Colab/IMS. Tail holdout rows (>= 3,250,000) and official valid/test are never read.

## Verified assets (checked before this file was written)
- (a) `experiments/pcqm_tgt_neural_dist_500k_20261204/models.py` line 94 (the ruling says line 91): `TGTNet.logits` averages `table[g,i+1,j+1]` and
  `table[g,j+1,i+1]` (32-channel pair vectors, `pair_channels` = 32) and only then applies the 64-bin `head`. So the two single-direction
  distributions come from the same frozen head applied to each ordered vector.
- (b) Fronts: `D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt` (front A, rows [0,250K), sha256 6ac11ec2...cc26) and
  `.../foldB/base/final_ema.pt` (front B, rows [250K,500K), `fold_meta.json` rows_lo 250000, sha256 2b3e610e...4016). Both `completion.json`
  status COMPLETE, 60 passes, `identity.passes` 60, 250,000 graphs per pass in `train_log.jsonl`, same recipe (seed 42, base arch), different digests.
- (c) DFT labels for training rows: `D:/molgap-artifacts/dft_sidecar_500k_v3_20261121` (status complete, rows [0,500000), SDF sha 8690db7b...),
  loaded by `sidecar.Cohort` with the engine.LOCAL defaults (v1 and v3 complete, v2 rejected; the engine default is v3). 64 bins of width
  8/63 A on [0,8) A, bin 63 = d >= 8 A (overflow).
- (d) Frozen 500K front M1_molmean sha256 cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f (`runtime.CHECKPOINTS["m1"]`), frozen back C1
  sha256 845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263, harness = `experiments/pcqm_distance_oracle_bands_500k_20261219/oracle_bands.py` (reproduces C1 dev 91.676 on 50K rows).

## Rows and leakage rules
- Screening: front A is scored only on rows [250K,500K), front B only on rows [0,250K). Never mix the two models' hidden vectors.
  DFT distances of those rows serve ONLY as pair labels for the calibrators; they are not used in any gap evaluation.
- Dev rows [501000,550000) (49,000) are read ONLY in the final stage, after the screening gates pass and this protocol is frozen.
- Molecules whose heavy-atom graph (non-isomeric canonical SMILES) also occurs in the front's own training half are dropped from both the
  calibration and the test part of that half.
- Scaffold group = Bemis-Murcko scaffold SMILES; acyclic molecules use the generic skeleton (all atoms `*`, all bonds single) as a fixed
  acyclic topology group. Part assignment per scaffold group: `blake2b(group)` -> int, test part if `value % 10 < 4`, else calibration part.
  Strict unseen scaffold slice: test molecules whose group does not occur in the front's training half (calibration part is disjoint by construction).
- A final calibrator uses OOF features of both halves (calibration + test parts, duplicates dropped) -- screening results are never used for tuning it.

## Eligible pairs (decided from the 2D graph and the front's own distribution, never from truth)
Pair (i<j), valid molecule (DFT coordinates exist, only needed for the label), hop = shortest path in {3} or {4,5,6}. Take the original
64-bin distribution pbar = softmax(head(0.5*(f_ij + f_ji))). Local peak at bin b: pbar[b] > pbar[b-1] and pbar[b] >= pbar[b+1], bin 63 never a peak.
Top peak a = highest local peak. Second peak c = highest local peak with |c-a| >= 3. Windows = {a-1,a,a+1} and {c-1,c,c+1}; both must lie inside
bins 0..62 (no overflow bin, complete). The lower-index peak is "near", the other "far". No mass threshold is applied (reported as eligible
fraction by band, plus a contested slice where the minor window carries >= 0.10 mass, descriptive only). Targets: label 0 = DFT bin in the near
window, 1 = in the far window, 2 = outside.

## Features (the calibrators see only these)
Common to both arms: hop, spacing c-a, near-peak bin, near/far peak heights, full-distribution entropy, near-window mass mn, far-window mass mf,
ratio mn/(mn+mf), total window mass, plus symmetric undirected end-atom context: element, degree, ring flag of both ends sorted by (element, degree, ring)
(low end, high end).
CONTROL extra group (three redundant monotone transforms of the probability features: outside mass mo = 1-mn-mf, log mn, log mf).
CANDIDATE extra group (same width): |p_ij - p_ji| summed over the near window, over the far window, over all bins outside the two windows,
where p_ij = softmax(head(f_ij)), p_ji = softmax(head(f_ji)). Absolute value makes it swap-invariant; the swap test (reverse every pair's atom
order, features and predictions must be identical) is run in code on real batches.
Calibrator (identical for both arms): sklearn `HistGradientBoostingClassifier` (multinomial log-loss, max_iter 300, learning_rate 0.08,
max_leaf_nodes 31, min_samples_leaf 200, l2 1.0, early stopping on 10% internal split, 15 rounds, fixed seed, element codes categorical),
fitted on at most 1.5M eligible pairs with molecule-equal sample weights. Same pair subsample, same seed for both arms. The control is thus a strong
regularised non-linear calibration of the original probabilities and context; the only difference is the swapped feature group.

## Metric and screening gates (per front, on its test part)
Per molecule: mean over its eligible pairs (hops 3-6) of the 3-class Brier score (sum over 3 classes of squared difference to the one-hot label).
Molecule-equal-weight mean. Lists by band (3 / 4-6) and eligible fractions. Paired difference D = Brier(candidate) - Brier(control) per molecule;
95% CI by block bootstrap over blocks of 1000 consecutive source rows (2000 resamples, seed 1). Also reported: Brier of the uncalibrated original
(near -> mn, far -> mf, outside -> mo) and control-vs-original.
- G0 (no signal): if the 90th percentile over eligible pairs of the total variation 0.5*sum_b |p_ij - p_ji| is below 0.01 in either half,
  verdict STOP_NO_DIRECTION_SIGNAL.
- G1: in EACH half D < 0 with CI upper bound < 0 on the combined 3-6 hop set, and the strict-unseen-scaffold slice has D < 0 (same sign).
  Otherwise STOP_BRIER_NOT_BETTER. Band-level signs reported, not gated.
- G2 shuffle: shuffle the three directional features of the test part across molecules inside cells (sorted element pair, sorted degree pair, hop,
  tercile of mn over the front's test part), pairs from different molecules only, 3 shuffles, fitted candidate unchanged. Let G = -D (gain), Gs =
  gain with shuffled features (mean of 3). Pass when Gs <= 0.25*G in both halves. Otherwise STOP_SHUFFLE_FAIL (the direction attribution stops).
Verdict order: G0, then G1, then G2. All screening numbers are reported whatever the verdict. If a gate fails, the dev scoring is not run.

## Final stage (only if G0, G1, G2 pass)
Refit one control and one candidate calibrator (same settings) on the combined OOF features of both halves (calibration + test parts, duplicates
dropped, <= 1.5M pairs). Apply each to the frozen 500K M1 on dev rows [501000,550000): eligible pairs (same definition on the M1 distribution,
all hops 3-6, all molecules) get a new near/far mass split: q = calibrator output (near, far, out); r = q_near/(q_near+q_far); new window masses
(M*r, M*(1-r)) with M = mn+mf, the within-window shapes and outside bins are untouched (multiply each window's bins by the new/old mass).
Ineligible pairs are unchanged. The modified probabilities go through the same Expected-RBF input (`c1.dist_in.features`) into the frozen C1,
K=1, single forward, one pass per arm: original, control, candidate. MAE on the 49,000 rows (and the 50,000-row reference for the original: must
reproduce 91.676 +- 0.05). Paired differences with 95% block bootstrap CI (blocks of 1000 consecutive rows, 5000 resamples, seed 1).
Promotion bar (ruling): candidate < control AND candidate < original, each by >= 1.0 meV with the paired 95% CI upper bound < 0. If only the control
improves on the original by that bar, report the simplified result (plain calibration) and close the direction route. Otherwise no promotion.
Scale-up only at >= 3 meV.

## Not done / known limits (stated now)
Calibrators are fitted on features of 250K-row fronts and applied to the 500K front M1 (more confident); this shift is only tested by the
final dev scoring. The Dirichlet-style affine calibrator is not run separately (the tree calibrator over the same inputs is the strong control).

## Amendment 1 (2026-12-19, committed before any result was read; after advisor review of the protocol)
1. Back input (ruling line 62: the backend updates only the RBF expectation; the original entropy and std stay as frozen old-front features).
   The modified-probability input is `cat(p_mod @ rbf_table, entropy_orig, std_orig)`, NOT `c1.dist_in.features(p_mod)`. This supersedes the sentence
   in "Final stage" that sends p_mod through `c1.dist_in.features`. Ineligible pairs and the original arm use the unchanged `features(pbar)`.
2. Rows: the final stage reads only dev rows [501000,550000). The reference for the unmodified original is 92.005 meV on those 49,000 rows
   (oracle-bands decision), tolerance 0.05; the 50,000-row 91.676 is not recomputed (rows 500000-500999 are never read).
3. Loading checks in the extraction job: the seed-42 shape-donor patch of `construct_family_model` (copied from oracle_bands.py); assert that
   `head(0.5*(f_ij+f_ji))` computed here equals `TGTNet.logits` exactly; log each front's mean pair CE on ~2K rows of its own training half and
   ~2K rows of the other half (expect own ~0.7, other ~1.2). If front B looks in-sample on [0,250K) (own-half CE equal to the other half's),
   stop and report: its training range is confirmed only by `train_log.jsonl` (250,000 graphs per pass) and the identity `rows` 500000, since
   `fold_meta.json` was written after training.
4. Unparsable SMILES get no graph key / scaffold group (never match as duplicates of each other) and are dropped from the screening.

## Amendment 2 (2026-12-19, committed BEFORE the control-only dev scoring is run; lead's instruction after STOP_BRIER_NOT_BETTER)
The direction route stays closed (verdict unchanged). This micro-test answers the ruling's fallback: "if only plain calibration helps, report that
simplified result". Dev rows are read for the first time here; no other dev scoring happens in this experiment.
1. Question: does the CONTROL calibrator alone (context-aware 3-class near/far/outside window-mass calibration, no directional feature) lower the
   dev gap MAE of the frozen 500K front M1 + frozen C1 (K=1, single pass, eval mode)?
2. Arms: ORIGINAL (unmodified; anchor 92.005 meV on dev rows [501000,550000), tolerance 0.05) vs CONTROL-calibrated (primary).
   Secondary row, labelled secondary: CONTROL applied only to eligible pairs whose minor window carries >= 0.10 mass (min(mn,mf) >= 0.10).
3. Calibrator: ONE control calibrator (calib.py settings and features exactly as in the protocol, arm "control"), refit on the combined
   out-of-fold features of both halves: front A on rows [250K,500K) and front B on rows [0,250K) (train rows of the 500K range only, labels = DFT
   distances of those rows), calibration + test parts together, pairs of molecules with unparsable SMILES or whose graph is in the front's own
   training half dropped, at most 1.5M pairs sampled with seed 3 and molecule-equal weights. No dev rows and no tail rows are used. The
   features were extracted with the protocol per-bin version (rerun 1219-183526).
4. Application (primary): eligibility exactly as in the protocol (hops 3-6, two local peaks >= 3 bins apart, complete windows, no mass
   threshold) on the frozen M1 distribution. Only the split between the two windows changes: r = q_near/(q_near+q_far), new window masses
   (M*r, M*(1-r)), M = mn+mf; within-window shapes, total window mass and outside bins are unchanged; ineligible pairs unchanged.
   Back input = cat(p_mod @ rbf_table, entropy_orig, std_orig) (Amendment 1). One forward of M1 per batch, one C1 pass per arm.
5. Statistics: paired per-molecule difference (control - original), 95% CI by block bootstrap over blocks of 1000 consecutive rows, 5000
   resamples, seed 1. Also reported per rotatable-bond band (SMARTS of oracle_bands.py; bands 0, 1-2, 3-4, 5-7, >=8) and the secondary arm.
6. Rule (primary arm vs original): PROMOTE_FOR_REPLICATION if control is better by >= 1.0 meV and the CI upper bound < 0; BELOW_BAR if better with
   CI upper < 0 but by < 1.0 meV; WORSE if the CI lower bound > 0; NULL otherwise.
7. Caveat stated in advance: the back C1 was trained on in-sample (sharper) M1 outputs, while the calibrator is fit on out-of-sample outputs of
   250K-row fronts; the calibrator may therefore be mis-set for M1 on dev. The result measures exactly that deployed combination.
