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

## Blockers
- Missing frozen references stay pending, never retrained. Unknown remote state is `UNKNOWN`: reconcile first.
- TPU request metadata did not establish TPU execution; qualification stays pending under `platforms/_records/kaggle/preflight/`.
- No observation below releases adoption, scale-up, heartbeat or server takeover.

## Open Acceptance Items (owner branch holds the evidence)

- All 3 former rows (Real-tri-pair 500K, DeMol-CIN late give-back, GPT-T triplet norm 100K) closed 2026-11-30; the index carries no ACTIVE trajectory.
- Real-tri-pair 500K decision/dev_analysis are on desktop, but snapshot `5224ba52…` is missing so its `runs/` stays archived on `codex/exp/gptrans-real-tri-pair-500k-20261118`.
- Full-scale DeMol (3.25M rows, IMS BF16 B512, seed 42) closed `POSITIVE_UNDER_CONTRACT` (KEEP) on 2026-12-02; its [decision](experiments/pcqm_demol_full_scale_bf16_ims_20261130/decision.md) owns the numbers. Tail holdout 85.944 meV. DeMol + GPT-T s42 scored 83.932 meV against 85.349 meV for GPT-T s42 + s43 (-1.417 meV). Descriptive tail ensembles: four GPT-T members plus DeMol 83.020 meV, six members including S1 P1 82.746 meV. One seed only; a second seed or an official-validation read needs user authority.
- Full-scale S1 P1 (2D/3D mixed) scored 86.819 meV on the tail holdout and stays `INCONCLUSIVE`.
- Full-capacity 100K screens: PPGN (2.25M parameters) 182.60 meV and SSWL (2.06M parameters) 189.67 meV. Each beat its same-job control. The decision files say `STOP`, but the curves still fell in passes 40-60 and the learning rate decayed to 0, so scale-up is untested (agent interpretation, user-approved 2026-12-03; see `attribution.md` beside each decision on `archive`). A paired 500K run with a learning-rate-hold branch is prepared on `codex/exp/ppgn-sswl-500k-20261203` and not yet submitted.

## Queue (Kaggle T4x2, 100K; owner branches hold the evidence)
- Stage 1A pair-cosine distillation (`codex/exp/stage1a-pair-distill-100k-20261202`), Stage 1B Q1-gated vs uniform CCMD distillation (`codex/exp/stage1b-q1-ccmd-100k-20261202`), Stage 1C 3D-coordinate position denoising (`codex/exp/stage1c-coord-denoise-100k-20261202`). Results are not retrieved. Next action: retrieve, accept and read each against its own decision file.

## Needs Check (last record is old; confirm on the owner branch first)

| Item | Last known state | trajectory_id | Branch |
|---|---|---|---|
| K1 mean2 vs single-forward EMA 500K | Kaggle1 stopped at the frozen cost cap after 29/53 passes; partial exposure is not a reference | `TB-k1-mean2-single-ema-500k-20261013-mean2` | `codex/exp/k1-mean2-single-ema-500k-20261013` |
| K1 execution pair custody | Fused and initialized layouts ran 40 epochs; speed gates failed; initialized layout adopted for new declarations | `TB-molgap-k1-fused-layout-100k-s42-v3-fused_layout` | `codex/exp/k1-fused-layout-t4-100k` |
| K1 bounded single/EMA 500K (T4) | Worker stopped at the cost cap; matched partial passes mechanical, science INCONCLUSIVE | `TB-k1-single-ema-500k-t4-20261010` | `codex/exp/k1-colab-500k-efficient` |
| Native T4 cost / 100K quality | 40/40 complete; native qualification passes, single fails quality; closure blocked by allocation timing | `TB-k1-t4-cost-quality-single-100k-s42-v1` | `codex/exp/k1-t4-cost-quality-100k` |
| Standalone K1 EMA 100K | Version 2 ERROR with empty outputs; cause unresolved | `TB-k1-weight-ema-ema999-kaggle3-100k-s42-v1` | `codex/exp/k1-ema-100k-night-20261006` |
| Gaussian spectral 100K | 40/40 complete; fresh-pair gate fails; closure pending | `TB-k1-spectral-night-spectral-kaggle3-100k-s42-v1` | `codex/exp/k1-spectral-100k-night-20261006` |

## Operating Boundaries
- V5 stays stable: [common contract](docs/operations/MOLGAP_COMMON_DIRECTION_V5_FINAL.md), [desktop handoff](docs/operations/DESKTOP_AGENT_HANDOFF_V5_FINAL.md). No heartbeat, takeover or cross-machine live handoff.
- Remote work needs frozen identities, resumable checkpoints and durable outputs; IMS obeys [REMOTE_HANDOFF](platforms/REMOTE_HANDOFF.md).
- Common, OOD, P8-hard and official roles are not debugging or tuning data. Geometry keeps ETKDGv3+MMFF train/inference consistency.
- Router, MoE, replacement data and closed fusion need a genuinely new question.
- Old status text is in tag `docs-archive-20261124`.
