# Current State

This file owns the project recommendation, blockers and queue observations, not
evidence. [ROADMAP](ROADMAP.md) owns priorities; [BRANCHES](BRANCHES.md) owns
checkout routing; the [lifecycle map](docs/operations/LIFECYCLE_MAP.md) owns the
command order; [skills/](skills/README.md) own remote operations.

## Production Identity
- Track A recommendation: repaired-2M three-GPS dense pure 2D (registry `repaired_2m_dense_2d`; lower-cost preset `repaired_2m_equal_2d`).
- Public loader: `load_repaired_2m_2d` in `src/molgap/inference.py`.
- Authority: [Track A decision](production/04_evaluate/project_freeze/track_a_final_decision.md); [asset hashes](models/README.md).

## Track B
Track B predicts PCQM4Mv2 Gap only; it does not change Track A. Accepted full
EdgeState is the operational full-scale reference; the
[scale reassessment](experiments/pcqm_scale_transfer_reassessment/decision.md) owns the
limits of comparing 500K and full contracts. The [GPTrans 100K reference](experiments/pcqm_gptrans_t_100k_v4/decision.md)
is reusable but closed for 100K promotion. Official validation and test roles have
recorded consumption; reuse needs explicit authority ([reference roles](models/REFERENCE_INDEX.md)).
**For closed and open items by model family, read [families.md](research_memory/derived/families.md)**
(generated, never stale). A closed negative releases no successor, adoption, retry or scale-up.
Registered K1 and GPTrans runs use accelerated execution with no slow fallback
([K1](docs/operations/K1_EXECUTION.md), [GPTrans](docs/operations/GPTRANS_EXECUTION.md)).

Closed items below, newest evidence first by theme; every `decision.md` owns its numbers. `STOP` = `NEGATIVE_UNDER_CONTRACT`, `KEEP` = `POSITIVE_UNDER_CONTRACT`.

- 2026-12-21 closure (Colab L4, 3.25M rows): full-scale independent-M2 C1 ensemble, `ADOPT` (`KEEP`), frozen rule applied on `tail_holdout_v1` (pure 2D, K=8): equal-weight 3-model ensemble (registered C1 81.249 + member1 81.334 + member2 81.408) 79.201 meV, delta -2.047 meV [-2.192, -1.908] vs registered C1 alone (clears <=79.75 bar; ~127/230 CU); official validation and test untouched. [full indep members](experiments/pcqm_full_indep_members_colab_20261219/decision.md).
- 2026-12-23 closure (local, 500K): 253 distance bins, paired front, `PASS` -1.322 [-1.951, -0.635] meV; one front pair only, not adopted (the 35-pass 253-bin front did not reproduce a gain) ([decision](experiments/pcqm_finebin_paired_500k_20261222/decision.md)).
- 2026-12-23 closure (local, 500K): C1 distance-source dropout, `STOP` (+0.805 [-0.092, +1.723] meV) ([decision](experiments/pcqm_c1_source_dropout_500k_20261222/decision.md)).
- 2026-12-23 closure (500K): distillation from an independent M2 member, `STOP` (dev vs control: half weight -0.153 [-0.543, +0.217], full +0.229 [-0.499, +0.913] meV) ([decision](experiments/pcqm_c1_indep_distill_500k_20261222/decision.md)).
- 2026-12-23 closure (Kaggle, 500K, seed 42): two back-end modules on C1 only, `DROP` both (dev K=1 vs stored 92.005 meV: message filter +0.314 [-0.047, +0.659], triangle width 16 -0.210 [-0.502, +0.059]; bar <= -1.0). The added weights moved off zero (trained null); only the C1-only form is closed ([decision](experiments/pcqm_back_modules_500k_20261223/decision.md)).
- 2026-12-23 closure (Kaggle, 500K, seed 42): back end vs stored C1 92.005 meV dev K=1. Half-size front, `NON_INFERIOR` -0.456 [-1.403, +0.490] (borderline: limit +0.5; no gain claimed). DeMol3D back with expected-RBF, `DOES_NOT_BEAT_C1` +1.064 [+0.018, +2.040] ([decision](experiments/pcqm_back_front_pair_500k_20261223/decision.md)).
- 2026-12-23 closure (Kaggle, 500K, seed 42): two C1 add-on bundles, `DROP` both (dev K=1 vs stored 91.972 meV: structure +0.069 [-0.206, +0.328], recipe +0.315 [-0.149, +0.922]). Decision: `experiments/pcqm_c1_addons_500k_20261222/decision.md`.
- 2026-12-23 closure (Kaggle, 500K): 35-pass front with 253 distance bins, `ABANDON` (dev K=1 253-bin minus 64-bin +0.407 [-0.008, +0.843] meV, two fronts; second slot user-cancelled). Decision: `experiments/pcqm_fine_front35_500k_20261222/decision.md`.
- 2026-12-23 closure (Kaggle, 500K, one seed): M2 pretraining schedule, `INCONCLUSIVE`: warm start from front weights -0.514 [-1.680, +0.445] meV (replicate, not a pass), 75 passes -0.307 [-1.090, +0.434] (drop), vs stored 91.900. Decision: `experiments/pcqm_m2_schedule_500k_20261222/decision.md`.
- 2026-12-22 closure (Kaggle dual T4, 500K): fragment-coherent M2 pretraining noise (smooth nu 3 A; torsion), one seed per lane, `INVALID` under the frozen rule (clean-distance MAE 53.71 / 50.00 meV, below the 55-60 band), recorded `INCONCLUSIVE`; descriptive only: no C1 gain, torsion +1.30 meV worse than the paired control; no rerun. [M2 noise coherence](experiments/pcqm_m2_noise_coherence_kaggle_500k_20261222/decision.md).
- 2026-12-21 closures (Kaggle dual T4, 500K): same-platform four-start independent-M2 C1 `PASS` (`KEEP`, cross-M2 pairs 90.484 vs same-M2 controls 91.928, delta -1.443 meV [-1.630, -1.244], resid corr 0.9532 vs 0.9916, report-only 4-member K=1 89.535 / K=8 89.153) [indep M2 500K](experiments/pcqm_c1_indep_m2_kaggle_500k_20261219/decision.md); Stage 3 distance-loss weight 0.1 vs 0.5 `STOP` (`below_gate`, 91.033 vs 91.517, delta -0.483 meV [-0.884, -0.056]) [lambda denoise](experiments/pcqm_c1_lambda_denoise_500k_20261219/decision.md); distance-loss removal and timing `STOP` (`below_gate`, removal -0.010 [-0.771, +0.718], timing -0.004 [-0.468, +0.537]) [aux timing](experiments/pcqm_c1_aux_timing_500k_20261220/decision.md).
- 2026-12-21 closure (local): K1 batched Muon instead of AdamW in the 500K C1 back, seed 42 only, NULL (dev 91.260 vs matched control 91.490, delta -0.23 meV [-0.40, -0.06], tuning arm run to keep the GPU busy; no second seed). [Muon C1](experiments/pcqm_muon_c1_500k_20261221/decision.md).
- 2026-12-21 closure (local): interpolated-distance training at 500K, seed 42 only, NULL (C1 trained on q-mixed true-distance rows, dev 91.087 vs matched control 91.490, delta -0.40 meV [-0.59, -0.22], below the -1.0 meV bar so seed 43 was not run; the single-model 500K line looks plateaued). [interp training](experiments/pcqm_interp_train_500k_20261221/decision.md).
- 2026-12-20 closures (all local): front triangle 500K NEGATIVE (dev 91.47/91.26 vs controls 91.49/91.55; front 3-hop and 4-6-hop distance error slightly better, no Gap transfer), CIP chirality NULL (-0.39 meV, CI crosses zero), conformer-change location A0 STOP_NOT_ABOVE_ZERO (linear family; post-hoc tree probe on 3-hop environment is a lead only, not a test). [triangle](experiments/pcqm_front_triangle_500k_20261219/decision.md), [chirality](experiments/pcqm_cip_chirality_500k_20261219/decision.md), [A0](experiments/pcqm_conformer_response_a0_20261220/decision.md).
- Distance-error diagnostics on 500K dev rows (2026-12-19, no training, recommendation unchanged): true distances recover the Gap loss on 3-hop (about 16 meV) and 4-6-hop (about 18.6) pairs only; same-axis distance coupling bound 0.1-0.2 meV (STOP); two-direction readout adds nothing and plain peak-mass calibration gives -0.29 meV (NULL); same-graph molecules carry label spread that is about 60% of C1 error in 3-7 rotatable-bond bands (INCONCLUSIVE, band >=8 too small). [oracle](experiments/pcqm_distance_oracle_bands_500k_20261219/decision.md), [bound](experiments/pcqm_same_axis_bound_500k_20261219/decision.md), [direction](experiments/pcqm_direction_disagreement_500k_20261219/decision.md), [duplicates](experiments/pcqm_duplicate_graph_floor_20261219/decision.md).
- Full-scale two-stage (3.25M rows, Colab, seed 42; trained 2026-12-07, registered 2026-12-19), `INCONCLUSIVE`: tail holdout scored once before registration, no frozen rule. C1 K=8 81.249 meV, M3 K=8 83.052 meV, against 83.784 for the top leaderboard ensemble; single seed, descriptive only, no scale-up or selection. [Decision](experiments/pcqm_tgt_325m_s2s3_colab_20261207/decision.md).
- Full-scale two-stage with a DeMol3D back (3.25M rows, IMS A100, seed 42; run in 2026-12, registered 2026-12-23), `INCONCLUSIVE`: tail holdout scored once before registration, no frozen rule. K=1 84.425 / K=8 83.013 meV; descriptive only, no scale-up or model pick from it. Stage 2 6.5 h + stage 3 3.2 h (pass times). Decision: `experiments/pcqm_tgt_325m_demol3d_ims_20261207/decision.md`.
- Local 500K work closed 2026-12-16, dev rows, recommendation unchanged: 35 front passes are not worse than 60 and polar H is supported by one run, replication pending [short front](experiments/pcqm_front_short35_500k_20261215/decision.md); `fine` distance front reusable, cross-fit FAIL [push](experiments/pcqm_stage1_ceiling_push_20261211/decision.md); equal ensemble 86.52 meV [ensemble](experiments/pcqm_acc1_ensemble_20261212/decision.md); electronic summaries NEGATIVE [aux](experiments/pcqm_stage1_electronic_aux_20261212/decision.md); static graph STOP [graph](experiments/pcqm_c1_graph_speed_20261212/decision.md); speed-up INCONCLUSIVE [speed](experiments/pcqm_stage1_speedup_20261212/decision.md).
- C1 back capacity, 500K local (2026-12-16), accepted diagnostic, recommendation unchanged: from scratch, 5.9M to 23.9M parameters gives -1.81 meV (two seeds that share the backbone init), but the big arm adds +0.17 meV as an ensemble member; the negative-correlation pair and the full-scale capacity pair are `NO_TRAIN`. There is one production C1 back end; a new back-end seed would start from the same Stage 2 model. [Decision](experiments/pcqm_c1_capacity_500k_local_20261214/decision.md).
- Separate M2 pretraining for C1 members, 500K local (2026-12-17), accepted diagnostic, recommendation unchanged: the pair with c1@fine is -1.51 meV against same-M2 controls (residual correlation 0.952 against 0.98); inside the four-member ensemble the gain over a same-M2 member includes zero. One run, mixed platforms; next step is the user's. [Decision](experiments/pcqm_c1_indep_m2_500k_20261216/decision.md).
- Polar-H whole-chain replication, 500K Kaggle T4x2 (2026-12-17), NOT REPLICATED: 2 of 4 retrained pairs have the CI upper end below 0 (rule needed 3); all 8 point estimates are negative, mean dev -1.28 / sel -1.85 meV, below the 3 meV scale-up bar. No larger-scale use; reopen needs a new reason. [Decision](experiments/pcqm_polar_h_replicate_500k_20261216/decision.md).
- C1 back-end passes 40 versus 20, 500K Kaggle T4 (2026-12-17), NOT PASS, keep 20 passes: 40 passes is +0.24 meV (heavy-atom) and +0.60 meV (polar-H) worse than 20 on the two-seed mean; three of four runs positive. Seeds share the pretrained M2 init, so they are close replicates. No retry. [Decision](experiments/pcqm_c1_passes40_500k_20261216/decision.md).
- Matched 500K Stage 1B, KEEP (2026-12-03): uniform 3D CCMD −0.713 meV vs 2D teacher, Q1 15% −1.122 meV vs scratch. [Decision](experiments/pcqm_stage1b_matched_500k_20261202/decision.md).
- Two-stage pure neural distance, 500K, KEEP (2026-12-05): M3 K=8 91.855 meV (−10.118 vs GPTrans-T, −5.574 vs DeMol); 5-fold blend 95.852 to 90.351 meV. One seed; 3.25M needs its own contract. [Decision](experiments/pcqm_tgt_neural_dist_500k_20261204/decision.md).
- Full-scale Stage 1 distance predictor (3.25M), KEEP: delivered strict-loadable `final_ema.pt` for Stage 2/3. [Decision](experiments/pcqm_tgt_m1_full_hreg_ims_20261205/decision.md).
- 500K 3D-augmented cellular complex D3, KEEP (secondary 3.25M candidate): K=8 92.684/92.958 meV, OOF([M3, D3]) 89.541 meV; E2 −0.70 meV is under the −1.0 auto-promotion gate. [Decision](experiments/pcqm_tgt_demol_3d_500k_20261205/decision.md).
- 500K Stage 3 Expected-RBF, KEEP for K=1 and blend: C1 K=1 93.571 to 91.676 meV, OOF([M3, C1]) 90.551 meV; unfrozen C2 rejected. [Decision](experiments/pcqm_tgt_stage3_exrbf_500k_20261206/decision.md).
- DeMol 500K depth screen, `POSITIVE_BELOW_GATE`: L=12 −0.98 meV vs L=8 (gate 2.5), so L=8 stays. [Decision](experiments/pcqm_demol_capacity_depth_500k_20261130/decision.md). The width screen is pending and nothing is closed; evidence on `codex/exp/demol-capacity-500k-kaggle-20261130`.
- STOP, 100K: typed valence paths (+6.059 meV vs B0, [decision](experiments/pcqm_rank1_valence_paths_100k_20261203/decision.md)); E/Z stereo (missed all six slice gates, [decision](experiments/pcqm_rank2_ez_stereo_100k_20261203/decision.md)); 16-layer randomized-SMILES Transformer (265.259 vs 155.0 meV gate, permanent, [decision](experiments/pcqm_rank4_rand_smiles_100k_20261204/decision.md)).
- HardMol primitive-key attention, 100K, `LIMITED_AT_100K`: 25.86 meV worse than the atom-key control; one seed, confounded; no retry or scale-up. [Decision](experiments/pcqm_hardmol_backbone_100k_20261203/decision.md).
- STOP, 500K or full: SSWL scale-up (sswl_m −2.496 vs 3.0 meV gate, sswl_x `INCONCLUSIVE`, [decision](experiments/pcqm_sswl_scale_500k_20261203/decision.md)); full-scale SSWL-x (tail 92.562 vs 88.50 meV gate, permanent, [decision](experiments/pcqm_sswl_x_full_bf16_ims_20261204/decision.md)).
- STOP, sub-20M pure-2D 500K (2026-12-11): best K=1 91.450 vs C1 91.676 meV, line 89.5; A2 Stage 3 not run, so the weight-sharing pair is open. [Decision](experiments/pcqm_tgt_sub20m_500k_20261208/decision.md). Full code on `archive`.
- STOP/KILL (2026-12-11), full code on `archive`: direct coordinate generator Gate 2A (SPD4 0.2323 A vs 0.2265 line, [decision](experiments/pcqm_beyond_tgt_coord3d_500k_20261210/decision.md)); SpectralPath-GramNet v1 (30.4% overlap collapse, [decision](experiments/pcqm_spectralpath_gramnet_500k_20261211/decision.md)); SpectralPath v2 Round 1 ([decision](experiments/pcqm_spectralpath_v2_500k_20261211/decision.md)) and Round 2 diverged ([decision](experiments/pcqm_spectralpath_v2r2_500k_20261211/decision.md)); no Round 3.
- STOP, three 500K Stage 3 ablations (full code archived): DFT distillation +0.545/+0.809 meV ([decision](experiments/pcqm_tgt_stage3_distill_500k_20261206/decision.md)), exposure-bias calibration +1.156/+1.458 ([decision](experiments/pcqm_tgt_stage3_expbias_500k_20261206/decision.md)), pair-feature bridge +0.344/+0.816 ([decision](experiments/pcqm_tgt_stage3_pairbridge_500k_20261206/decision.md)).

## Blockers
- Missing frozen references stay pending, never retrained. Unknown remote state is `UNKNOWN`: reconcile first.
- TPU request metadata did not establish TPU execution; qualification stays pending under `platforms/_records/kaggle/preflight/`.
- No observation below releases adoption, scale-up, heartbeat or server takeover.

## Open Acceptance Items (owner branch holds the evidence)

- Real-tri-pair 500K decision/dev_analysis are on desktop, but snapshot `5224ba52…` is missing so its `runs/` stays archived on `codex/exp/gptrans-real-tri-pair-500k-20261118`.
- Full-scale DeMol (3.25M rows, IMS BF16 B512, seed 42) closed `POSITIVE_UNDER_CONTRACT` (KEEP) on 2026-12-02; its [decision](experiments/pcqm_demol_full_scale_bf16_ims_20261130/decision.md) owns the numbers. Tail holdout 85.944 meV. DeMol + GPT-T s42 scored 83.932 meV against 85.349 meV for GPT-T s42 + s43 (-1.417 meV). Descriptive tail ensembles: four GPT-T members plus DeMol 83.020 meV, six members including S1 P1 82.746 meV. One seed only; a second seed or an official-validation read needs user authority.
- Full-scale S1 P1 (2D/3D mixed) scored 86.819 meV on the tail holdout and stays `INCONCLUSIVE`.
- Full-capacity PPGN and SSWL 500K pairs closed 2026-12-03 (dev rows, pass-60 EMA, seed 42; [decision](experiments/pcqm_ppgn_sswl_500k_20261203/decision.md) owns the numbers): PPGN 154.64 meV is `STOP` (100K pair effect gone; the learning-rate-hold control is 11.9 meV worse, so the gain came from annealing); SSWL 115.33 meV is `INCONCLUSIVE` (dual beats single by about 3.3 meV, learning-rate test mixed, no scale-up). The 100K notes on `archive` are marked superseded; a second SSWL seed needs user authority.

## Queue (Kaggle T4x2; owner branches hold the evidence)
- Stage 1A pair-cosine distillation, Stage 1B Q1-gated CCMD and Stage 1C coordinate denoising at 100K all closed `NEGATIVE_UNDER_CONTRACT` (single seed, dev rows; read each `decision.md` on `archive` for pcqm_stage1a_pair_distill / stage1b_q1_ccmd / stage1c_coord_denoise 100k 20261202). The matched 500K Stage 1B follow-up closed `POSITIVE_UNDER_CONTRACT` (see above). No queued job is recorded here; read live state with `platforms/kaggle/check_quota.py` and `platforms/kaggle/dashboard.py`.

## Needs Check

K1 line sealed; the six old 100K/500K check items are on `archive` and no longer tracked (see archive and each decision).

## Operating Boundaries
- V5 stays stable: [common contract](docs/operations/MOLGAP_COMMON_DIRECTION_V5_FINAL.md), [desktop handoff](docs/operations/DESKTOP_AGENT_HANDOFF_V5_FINAL.md). No heartbeat, takeover or cross-machine live handoff.
- Remote work needs frozen identities, resumable checkpoints and durable outputs; IMS obeys [REMOTE_HANDOFF](platforms/REMOTE_HANDOFF.md).
- Common, OOD, P8-hard and official roles are not debugging or tuning data. Geometry keeps ETKDGv3+MMFF train/inference consistency.
- Router, MoE, replacement data and closed fusion need a genuinely new question.
- Old status text is in tag `docs-archive-20261124`.
