# Protocol: where does the C1 -> true-distance gap come from? (inference only, 500K, pre-registered)

Written and committed BEFORE any result of this experiment was read. No training. No protected role is read.

## Question
At 500K scale C1 (Expected-RBF back, K=1, pure 2D) scores dev 91.676 meV. The same family fed true DFT distances
(M2_sigma015 oracle) scores 56.931 meV. About 35 meV separate them. How much of it comes from
(a) near pairs (1-3 bond hops) and (b) far pairs (>3 hops); (c) rigid vs flexible molecules (rotatable bonds,
bands 0 / 1-2 / 3-4 / 5-7 / >=8); (d) quantisation (true distance replaced by the 64-bin centre)?

## Assets (verified to exist, sha256 checked before use)
- C1 back: D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt
  sha256 845b624a08285b79e43619a310c49c5bcaadaf360f653fbbf51344f3d4bcc263 (matches gate3_cloud.json).
- Frozen M1 front used by C1: D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt
  sha256 cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f (runtime.py CHECKPOINTS["m1"], run_provenance.json).
- Oracle back M2: D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt
  sha256 00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68 (clean-DFT dev 56.931 in that decision).
- DFT dev distances: D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123 (manifest.json: rows 500000..549999, complete); fixed topology
  from the engine.LOCAL defaults. No sidecar is rebuilt.
- Code reused (not modified): experiments/pcqm_tgt_stage3_exrbf_500k_20261206 (ExpectedRBFDistanceInput, runtime) and
  experiments/pcqm_tgt_neural_dist_500k_20261204 (models, sidecar, eval_gates).

## Rows
Dev rows [500000, 550000) only (50,000 rows, fp32, K=1, batch 256 size-sorted as in training evaluation).
The reproduction check uses all 50,000 rows (references 91.676 and 56.931 are on 50,000 rows).
The precedent range of experiments/pcqm_c1_capacity_500k_local_20261214 is [501000, 550000) (49,000 rows, 1000-row gap
to the last training row). The DECISION below is evaluated on the 49,000-row range; the 50,000-row numbers are
reported next to it. Tail holdout (rows >= 3,250,000), official valid/test: never read.
Three dev molecules have no DFT coordinates (`valid` false). They get no substitution (predicted input kept);
the oracle reproduction condition instead zeros their distances exactly as the earlier oracle script did.

## Conditions
Hop = shortest path in the bond graph (unreachable counts as >3). Near = 1-3 hops, far = >3 hops. True distance = DFT.
C1 (trained on predicted probabilities; features = expected RBF of the 64-bin probabilities + entropy + std):
- C1_P: normal predicted input. Must reproduce 91.676 within 0.05 meV or the run stops and reports.
- C1_T_all / C1_T_near / C1_T_far: on all / near / far pairs the feature row is replaced by the RBF of the exact true
  distance (clamped to 8.5 A) with entropy 0 and std 0. Other pairs keep the predicted features.
- C1_Q_all / C1_Q_near / C1_Q_far: same, but the RBF of the 64-bin centre of the true bin (overflow bin = 8.2 A).
M2 oracle back (scalar distance input; trained on DFT distances with sigma 0.15 A noise):
- M2_repro: clean DFT distance on all pairs, invalid molecules zeroed. Harness check: 56.931 within 0.05 meV.
- M2_Pexp / M2_Pmode: M1 expected distance sum(p*centre) / M1 mode-bin centre on all pairs (own baselines).
- M2_T_all / M2_T_near / M2_T_far and M2_Q_all / M2_Q_near / M2_Q_far: true / bin-centre distance on the selected pairs,
  M1 expected distance (Pexp) on the others.
Outputs per molecule: source index, rotatable-bond count, valid flag, atom count, and the prediction under every condition.
Rotatable bonds: the SMARTS `[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]` count used by D:/molgap-artifacts/mining-20261214/mine_errors.py;
bands 0, 1-2, 3-4, 5-7, >=8. M1 distance error: expected-distance MAE per hop band (1, 2, 3, 4-6, >6) over all valid pairs,
and mode MAE over pairs with d < 8 A (the registered metric), overall and per rotatable band.

## Frozen reading rule
- Recovery (meV, positive = the true distances help): R_near = MAE(C1_P) - MAE(C1_T_near); R_far = MAE(C1_P) - MAE(C1_T_far).
  Confirming measure from the M2 oracle: R_near(M2) = MAE(M2_Pexp) - MAE(M2_T_near), R_far(M2) likewise.
- If R_near >= 10 meV on C1 AND R_near(M2) >= 10 meV: the front lacks near-range (triplet/angle) information; try the triplet-front route first.
- Else if R_far >= 2 x R_near on C1 AND R_far(M2) >= 2 x R_near(M2): the loss is long-range / conformer-ambiguity dominated; the triplet-front route is closed.
- Otherwise (including C1 and M2 disagreeing, or R_near < 10 but R_far < 2 x R_near): report as mixed.
- C1 true-distance inputs are off-distribution (C1 never saw one-hot features); this is why the M2 measure confirms. If C1_T_all
  is worse than C1_P, the C1 substitution reading is void and only the M2 measure is used (stated as such, no new rule).
- Quantisation loss = MAE(T_all) - MAE(Q_all) is reported for C1 and M2 (no gate).
Rotatable bands are reported, not gated. No claim of RML closure unless `check --frozen` passes.
