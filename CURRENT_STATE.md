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

- Matched 500K Stage 1B closed `POSITIVE_UNDER_CONTRACT` (KEEP) on 2026-12-03. Both seed-42 pass-60 development comparisons passed: uniform 3D CCMD vs 2D teacher (−0.713 meV) and Q1 15% 3D CCMD vs scratch (−1.122 meV). The [decision](experiments/pcqm_stage1b_matched_500k_20261202/decision.md) records the two Kaggle sessions and the replication scope.
- Blueprint Rank #1 typed valence paths closed 2026-12-03 as STOP (NEGATIVE_UNDER_CONTRACT). At 100K, J missed both non-aromatic macro gates and regressed by +6.059 meV overall against B0. [Decision](experiments/pcqm_rank1_valence_paths_100k_20261203/decision.md).
- HardMol primitive-key attention closed 2026-12-03 at 100K as NEGATIVE_UNDER_CONTRACT (LIMITED_AT_100K). The primitive arm is 25.86 meV [24.59, 27.08] worse than the same-size atom-key control; one seed, confounded change, architecture not rejected. No retry or scale-up is released. [Decision](experiments/pcqm_hardmol_backbone_100k_20261203/decision.md).
- DeMol 500K depth screen closed `POSITIVE_BELOW_GATE`: L=12 beat L=8 by 0.98 meV at pass 60 (seed 42), under the 2.5 meV gate, so L=8 stays. [Decision](experiments/pcqm_demol_capacity_depth_500k_20261130/decision.md). The paired width screen is still pending: W=192 was 2.10 meV worse than control, strict acceptance binding is missing, nothing is closed. Its evidence stays on `codex/exp/demol-capacity-500k-kaggle-20261130`.
- Rank 2 ligand-relative E/Z stereo at 100K closed as STOP (NEGATIVE_UNDER_CONTRACT). The candidate improved overall development MAE against all three controls and missed all six E/Z slice and stereoisomer contrast gates. [Decision](experiments/pcqm_rank2_ez_stereo_100k_20261203/decision.md).
- SSWL capacity scale-up at 500K closed as STOP (NEGATIVE_UNDER_CONTRACT). Primary sswl_m improved development MAE by 2.496 meV against a 3.0 meV gate with supported data-limited attribution. Secondary sswl_x was INCONCLUSIVE. [Decision](experiments/pcqm_sswl_scale_500k_20261203/decision.md).
- Blueprint Rank #4 16-layer randomized-SMILES pure sequence Transformer at 100K closed as STOP (NEGATIVE_UNDER_CONTRACT, permanent stop). Best arm `B_rand_rope` scored 265.259 meV against the 155.0 meV gate (`> 165 meV` permanent-stop threshold) and added +0.001 meV (`w = 0.0003`) to the 500K DeMol + GPT-T blend. [Decision](experiments/pcqm_rank4_rand_smiles_100k_20261204/decision.md).
- Full-scale SSWL-x (10.86M, 3.25M rows, IMS A100 BF16 B512, seed 42, 6.759 A100-h) closed as STOP (NEGATIVE_UNDER_CONTRACT, permanent stop). Pass-60 primary EMA scored 92.562 meV standalone on `tail_holdout_v1` (gate `<= 88.50 meV`), moved the 6-member incumbent (82.746 meV) by −0.015 meV [−0.067, +0.037] to 82.731 meV (gate `<= −0.50 meV`), and regressed the 3-family equal blend by +0.096 meV. [Decision](experiments/pcqm_sswl_x_full_bf16_ims_20261204/decision.md).
- Two-stage pure neural distance architecture at 500K (`pcqm_tgt_neural_dist_500k_20261204`, seed 42, FP32, 4 Kaggle dual-T4 sessions, 16.440 wall-h / 32.879 T4-h, 100% pure-2D inference) closed `POSITIVE_UNDER_CONTRACT` (KEEP) on 2026-12-05. All 3 serial gates and 4/4 Stage 3 arms passed. Primary winner `M3_molmean_s015_sample` scored 91.855 meV preregistered K=8 headline (`−10.118 meV [−10.741, −9.509]` vs 500K GPTrans-T 101.972 meV; `−5.574 meV` vs 500K DeMol 97.428 meV), 91.159 meV K=8 M1-only dropout, and cut the 5-fold OOF DeMol + GPTrans-T blend from 95.852 to 90.351 meV (`−5.500 meV`). Single seed at 500K; 3.25M scale-up requires a separate contract. [Decision](experiments/pcqm_tgt_neural_dist_500k_20261204/decision.md).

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
