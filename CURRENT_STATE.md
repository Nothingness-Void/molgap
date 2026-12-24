# Current State

This file owns the recommendation, blockers and queue observations, not evidence; each linked
`decision.md` owns its numbers. Priorities: [ROADMAP](ROADMAP.md). Branches: [BRANCHES](BRANCHES.md).

## Production identity (Track A)
- Recommendation: repaired-2M three-GPS dense pure 2D (registry `repaired_2m_dense_2d`; lower-cost preset `repaired_2m_equal_2d`), loader `load_repaired_2m_2d` in `src/molgap/inference.py`.
- Authority: [Track A decision](production/04_evaluate/project_freeze/track_a_final_decision.md), [asset hashes](models/README.md).

## Track B (PCQM4Mv2 Gap only; never changes Track A)
- Best full-scale result: independent-M2 C1 three-model ensemble, `KEEP`, 79.201 meV on the tail holdout ([decision](experiments/pcqm_full_indep_members_colab_20261219/decision.md)).
- Full-scale DeMol `KEEP`, 85.944 meV tail; DeMol + GPT-T s42 83.932 meV; one seed ([decision](experiments/pcqm_demol_full_scale_bf16_ims_20261130/decision.md)). Full-scale S1 P1 is `INCONCLUSIVE` (86.819 meV).
- Next step, not authorized or sized: full-scale polar H. 500K support: [decision](experiments/pcqm_front_hreg_500k_20261224/decision.md) (`GO`); T4 cost probe: [decision](experiments/pcqm_full_scale_probe_t4_20261224/decision.md).
- Latest 500K adoption (polar-H chain recipe only): denoising weight 0.1 ([decision](experiments/pcqm_c1_polar_lambda_500k_20261223/decision.md)).
- Official validation and test roles have recorded consumption; reuse needs explicit authority ([reference roles](models/REFERENCE_INDEX.md)). Scale comparisons: [reassessment](experiments/pcqm_scale_transfer_reassessment/decision.md).
- Closed and open items by family: [families.md](research_memory/derived/families.md) and the [experiment index](experiments/README.md). A closed negative releases no successor, retry or scale-up.

## Blockers
- Missing frozen references stay pending, never retrained. Unknown remote state is `UNKNOWN`: reconcile first.
- TPU execution was never established; qualification stays pending under `platforms/_records/kaggle/preflight/`.

## Open acceptance items
- Real-tri-pair 500K: decision is on desktop, snapshot `5224ba52…` is missing, so `runs/` stays archived on `codex/exp/gptrans-real-tri-pair-500k-20261118`.
- DeMol capacity width screen is pending; evidence on `codex/exp/demol-capacity-500k-kaggle-20261130`.
- DeMol full scale: a second seed or an official-validation read needs user authority. SSWL 500K is `INCONCLUSIVE`; a second seed needs user authority.

## Queue and storage
- No queued job is recorded here. Read live state with `platforms/local/resources.py`.
- Storage reclaim guard, pending or inconclusive owners whose artifacts stay: `pcqm_acc1_ensemble_20261212` `pcqm_c1_graph_speed_20261212` `pcqm_demol_capacity_depth_500k_20261130` `pcqm_direction_disagreement_500k_20261219` `pcqm_direction_screen_100k_20261114` `pcqm_distance_angle_500k` `pcqm_distance_oracle_bands_500k_20261219` `pcqm_duplicate_graph_floor_20261219` `pcqm_front_short35_500k_20261215` `pcqm_full_scale_probe_t4_20261224` `pcqm_gptrans_real_tri_pair_500k_20261118` `pcqm_m2_noise_coherence_kaggle_500k_20261222` `pcqm_m2_schedule_500k_20261222` `pcqm_polar_h_replicate_500k_20261216` `pcqm_ppgn_sswl_500k_20261203` `pcqm_same_axis_bound_500k_20261219` `pcqm_sswl_scale_500k_20261203` `pcqm_sswl_x_full_bf16_ims_20261204` `pcqm_stage1_ceiling_push_20261211` `pcqm_stage1_electronic_aux_20261212` `pcqm_stage1_speedup_20261212` `pcqm_tgt_325m_demol3d_ims_20261207` `pcqm_tgt_325m_s2s3_colab_20261207`; also pending artifact folders `diagnostics` `electronic-aux-20261212` `polar-h-full-prep-20261224` `polar-h-proof-20261215` `polar-h-replicate-20261216` `direction-screen-20261114` `same-axis-bound-20261219`

## Operating boundaries
- No heartbeat, takeover or cross-machine live handoff. Remote work needs frozen identities, resumable checkpoints and durable outputs; IMS obeys [REMOTE_HANDOFF](platforms/REMOTE_HANDOFF.md).
- Common, OOD, P8-hard and official roles are not tuning data. Geometry keeps ETKDGv3+MMFF train/inference consistency.
- Earlier status text: `git show 6594881a6:CURRENT_STATE.md` and tag `docs-archive-20261124`.
