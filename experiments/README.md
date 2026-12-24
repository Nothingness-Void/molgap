# Experiments

[C1 capacity 500K](pcqm_c1_capacity_500k_local_20261214/protocol.md) | [Decision](pcqm_c1_capacity_500k_local_20261214/decision.md)

Local runs closed 2026-12-17
- `infra_cpu_test_pair_20261217/`, `infra_cpu_test_single_20261217/`, `infra_cpu_test_family_20261217/`, `infra_cpu_test_ims_20261217/`, `infra_cpu_test_ims2_20261217/` — CPU-only route tests (no science): they prove submit, pause, resume, retrieve and close on Kaggle and IMS; see `protocol.md` in each
- `infra_colab_smoke_20261224/` — Colab route test (no science) and template for a new Colab job; see `protocol.md`
- `infra_modal_smoke_20261224/` — Modal route test (no science): pause, resume and retrieval on a paid T4; see `protocol.md`
- `pcqm_c1_indep_m2_500k_20261216/` — a separate M2 pretraining for C1 ensemble members, pass

Local runs closed 2026-12-16
- `pcqm_front_short35_500k_20261215/` — 35-pass distance front against 60
- `pcqm_stage1_ceiling_push_20261211/` — distance-front ceiling push
- `pcqm_acc1_ensemble_20261212/` — equal-weight heterogeneous ensemble
- `pcqm_stage1_electronic_aux_20261212/` — electronic summaries, negative
- `pcqm_c1_graph_speed_20261212/` — static graph step, stopped
- `pcqm_stage1_speedup_20261212/` — speed-up code, inconclusive

Local Stage 1 diagnostics (2026-12-11)
- `pcqm_stage1_diag_d1d5_20261211/` — D1–D5 zero-training checks
- `pcqm_stage1_rotdiag_local_20261211/` — rotatable-pair error attribution

[GPTrans triplet-return normalization100K](pcqm_gptrans_triplet_norm_100k_20261104/decision.md)
is closed without adoption. Both candidates miss the3meV gate against retained
PairNorm; both strict replay entries are complete with no exclusions.
See [attribution](pcqm_gptrans_triplet_norm_100k_20261104/analysis.md) and
[custody](pcqm_gptrans_triplet_norm_100k_20261104/terminal_custody.md).

[GPTrans normalization-decay and multi-EMA100K](pcqm_gptrans_norm_ema_100k_20261104/decision.md)
is closed without adoption: normalization exemption regresses1.768meV;
EMA0.9999 regresses on both trajectories. Two strict replay entries are complete.
See [attribution](pcqm_gptrans_norm_ema_100k_20261104/analysis.md) and
[custody](pcqm_gptrans_norm_ema_100k_20261104/terminal_custody.md).

[K1 scale attribution](pcqm_k1_scale_attribution_20261025/README.md) combines
the historical comparison audit with an accepted fixed five-state NO_TRAIN
diagnostic. The tested Clean-BN procedure does not recover the negative tail:
sampled training fit improves while development worsens. It qualifies neither
module stacking nor a universal capacity/early-plateau explanation. No adoption
or new training is released; the original training replay qualification is separate.

[K1 tail regularization500K](pcqm_k1_tail_regularization_500k/README.md) is closed
negative with two complete strict replay entries and no exclusions. Its full
source history is archived; desktop retains byte-verified canonical evidence,
configuration and qualification, without the rejected preparation implementation.

K1 equal-content hop-shell100K is terminally accepted with two complete strict
replay entries. The1.116meV ordered-shell gain misses its3meV gate; both training
and local frozen-shell attribution are closed without adoption.
[Analysis and qualification](pcqm_k1_hop_shell_100k/analysis_zh.md),
[archived source and artifact custody](pcqm_k1_hop_shell_100k/terminal_custody.md).

[Retained hop-fusion qualification](pcqm_k1_hop_fusion_qualification/analysis_zh.md)
is accepted NO_TRAIN CPU arithmetic. Fixed four-expert output complementarity
does not establish module stacking, strict fusion replay or500K transfer.

Closed experiments imported by `experiment_cli import-closure` (decision, protocol and small evidence only; outcomes in [families.md](../research_memory/derived/families.md)); each entry is directory (source branch under `codex/exp/`, tip at import): `pcqm_delta_gap_mmp_diag_20261124/` (`pcqm-delta-gap-mmp-diag-20261124`@23d0e957), `pcqm_gptrans_hl_gauss_100k_20261118/` (`gptrans-hl-gauss-100k-20261118`@d64ffdf9), `pcqm_gptrans_query_readout_ad_100k_20261105/` (`gptrans-query-readout-100k-20261105`@83d1542e), `pcqm_gptrans_query_readout_bc_100k_20261105/` (`gptrans-query-readout-100k-20261105`@83d1542e), `pcqm_gptrans_real_tri_late3_100k_20261118/` (`gptrans-real-tri-late3-100k-20261118`@5af2fc23), `pcqm_gptrans_real_tri_p2n_100k_20261118/` (`gptrans-real-tri-p2n-100k-20261118`@4bf066c5), `pcqm_gptrans_real_tri_pair_100k_20261118/` (`gptrans-real-tri-pair-100k-20261118`@f8434cf4), `pcqm_gptrans_real_tri_rcdrop_100k_20261118/` (`gptrans-real-tri-rcdrop-100k-20261118`@e09d470e), `pcqm_gptrans_real_tri_vread_100k_20261118/` (`gptrans-real-tri-vread-100k-20261118`@7ddb6866), `pcqm_gptrans_rrwp_pairffn_100k_20261118/` (`gptrans-rrwp-pairffn-100k-20261118`@47defc70), `pcqm_gptrans_split_ensemble_500k_20261112/` (`gptrans-split-ensemble-500k-20261112`@d78503f7), `pcqm_gptrans_tokengt_100k_20261113/` (`gptrans-tokengt-100k-20261113`@1a24a4a3), `pcqm_gptrans_tokengt_bond_100k_20261117/` (`gptrans-tokengt-bond-100k-20261117`@ecffc4d2), `pcqm_grit_spse_100k_20261118/` (`grit-spse-100k-20261118`@45744921), `pcqm_k1_degree_calibration_100k_20261107/` (`k1-degree-calibration-100k-20261107`@2b3a2807), `pcqm_k1_ec_gate_100k_20261106/` (`k1-ec-gate-100k-20261106`@bf35618f), `pcqm_k1_graph_rms_muon_500k_20261117/` (`k1-graph-rms-muon-500k-20261117`@47011774), `pcqm_k1_history_read_100k_20261106/` (`k1-history-read-100k-20261106`@2bc6463a), `pcqm_k1_line_graph_bond_500k_20261118/` (`k1-line-graph-bond-500k-20261118`@77f8336e), `pcqm_k1_message_statistics_100k_20261106/` (`k1-message-statistics-100k-20261106`@16f51395), `pcqm_k1_muon_500k_20261106/` (`k1-muon-500k-20261106`@6b824342), `pcqm_k1_muon_gptrans_fusion_500k_20261108/` (`k1-muon-gptrans-fusion-500k-20261108`@df7080b7), `pcqm_k1_muon_wd_500k_20261111/` (`k1-muon-wd-500k-20261111`@ddd7584f), `pcqm_k1_muon_wd_500k_20261111_s43/` (`k1-muon-wd-500k-20261111`@ddd7584f), `pcqm_k1_nb_topa_500k_20261118/` (`k1-nb-topa-500k-20261118`@f90414d6), `pcqm_k1_nested_subgraph_100k_20261113/` (`k1-nested-subgraph-100k-20261113`@52d51051), `pcqm_k1_read_batched_muon_500k_20261107/` (`k1-read-batched-muon-500k-20261107`@6a006272), `pcqm_k1_read_calibration_100k_20261107/` (`k1-read-calibration-100k-20261107`@3659ef15), `pcqm_k1_rrwp_mixer_500k_20261118/` (`k1-rrwp-mixer-500k-20261118`@96b7de21), `pcqm_k1_soap_100k_20261106/` (`k1-soap-100k-20261106`@c6c9ba97), `pcqm_k1_swiglu_100k_20261106/` (`k1-swiglu-100k-20261106`@864667f5), `pcqm_k1_swiglu_prenorm_100k_20261106/` (`k1-swiglu-100k-20261106`@864667f5), `pcqm_tb_eigengnn_100k_20261118/` (`tb-eigengnn-100k-20261118`@3a93d60e).

The closure-only import omitted multi-hop edge E1 because of a conflict with `decision_e2.md`. Cutlass-GT 100K has a strict-qualification gap because its staging directory was never committed.

[Baseline presets](presets/README.md) hold hash-pinned recipe, data and target pins that scientific
inputs reuse instead of copying.

One directory per **question**, never per calendar phase. A phase number ages;
a question does not. Anything whose output does not enter the model registry or
change the recommended predictor belongs here rather than in `production/`.

Each directory holds its own decision record and evidence. Read the decision
first; the metrics beside it are backup, not the entry point.

Track ownership is defined only in `TRACKS.md`: general-model work belongs to
Track A, PCQM leaderboard specialists to Track B, and architecture discovery to
Track C.

| Question | Verdict | Directory |
|---|---|---|
| Does a prediction-only cross-fitted gate beat fixed K1 plus GPTrans averaging? | NO_TRAIN saved-prediction diagnostic; the gate misses its frozen 1 meV rule; models were already selected on this development role, no adoption or official role used | [Decision](pcqm_pairnorm_prediction_router_500k/decision.md) |
| Does fixed-weight K1 plus GPTrans prediction fusion lower development MAE? | NO_TRAIN saved-prediction diagnostic on selection-used development rows; selection-set description only, no adoption or official role used | [Decision](pcqm_k1_gptrans_pairnorm_fusion_500k/decision.md) |
| K1 MsgNorm fixed versus learned scale at 100K? | Learned scale 1.364 meV better but misses the 3 meV gate; fixed CLOSED, learned NEGATIVE_UNDER_CONTRACT; no adoption or scale-up | [Terminal decision](pcqm_k1_message_norm_100k/terminal_decision.md) |
| K1 normalization mechanism screen (position, scope, gain) at 100K? | No arm clears the 3 meV nomination: Pre RMS and Post-Node AdaRMS NEGATIVE_UNDER_CONTRACT, Post-Graph RMS best at 1.645 meV; no adoption or scale-up | [Terminal disposition](pcqm_k1_norm_mechanisms_100k/terminal_decision_20261023.md) |
| Local K1 ten-epoch pause and resume lifecycle exercise? | Infrastructure verification only, not a scientific comparison; failed preflight attempt closed as INFRASTRUCTURE_ONLY | [Entry](local_k1_ten_epoch_flow/README.md) |
| Does halving the GPTrans BondLocal plus PairNorm learning rate improve500K? | Two60-pass arms strict replay-ready; lower rate worse0.515meV, negative; full history archived, no adoption | [Qualification and attribution](pcqm_gptrans_bondlocal_pairnorm_lr_500k/terminal_acceptance/qualification.md) |
| Does graph-wise message DropPath improve K1 at100K? | Two40pass arms strict replay-ready; candidate worse2.373meV, negative; full history archived, no adoption | [Qualification and attribution](pcqm_k1_message_droppath_100k/qualification.md) |
| Does fresh pair-update normalization improve BondLocal at100K? | Two60pass arms strict replay-ready;3.143meV gain passes the frozen gate; unadopted positive nomination, no500K/full release | [Qualification and attribution](pcqm_gptrans_bondlocal_pairnorm_100k/qualification.md) |
| Does retained pretraining initialization improve matched K1 500K single/mean2 recipes? | Four30pass arms strict replay-ready; pretrained endpoints worse0.924/1.916meV, both negative; complete history archived, no adoption | [Decision and attribution](pcqm_k1_initialization_forward_500k/terminal_acceptance/attribution.md) |
| Does detached mean correction improve beyond scale-only BatchRenorm in K1? | Two40pass arms strict replay-ready; affine worse1.6455meV, negative. Selected-LIVE Clean-BN increases gap to14.0371meV; no adoption, complete history archived | [Final attribution](pcqm_k1_batch_renorm_100k/final_attribution.md) |
| K1 single-forward True EMA 100K screen? | Unresolved: canonical trajectory is still ACTIVE and the handwritten positive decision is not verified; no verified EMA benefit | [Decision](pcqm_k1_single_true_ema_100k/decision.md) |
| Shared 100K operator profile? | Accepted execution diagnostic: K1 mean2 0.140257 eV and GPTrans local 0.142861 eV, descriptive only; no successor or promotion | [Entry](family_100k_operator_profile/README.md) |
| Shared checkpoint efficiency? | NO_TRAIN synthetic diagnostic: batched finite check cuts check plus atomic save time 10.7-22.9% with identical saved bytes; no quality or model claim | [Entry](family_checkpoint_efficiency/README.md) |
| T4 topology reuse comparison? | Worker wall down 15.0% (K1) and 15.7% (GPTrans) with bitwise-equal predictions; cause not isolated, INCONCLUSIVE, no promotion | [Entry](family_topology_t4_100k/README.md) |
| K1 clean second training view at 100K? | NEGATIVE_UNDER_CONTRACT: candidate 0.763 meV worse than fresh mean2, interval crosses zero, misses 3 meV gate; no adoption or scale-up | [Entry](pcqm_k1_clean_second_100k/README.md) |
| K1 T4 cost-quality comparison? | Seed43 attempt: both formal arms NO_TRAIN after qualification failure; no second-seed precision result, replay pair, retry or scale-up | [Entry](pcqm_k1_t4_cost_quality/README.md) |
| Does K1 Post-LN catch up under a160-pass schedule, lower LR or warmup? | Four arms accepted and RML finalized; original-LR LN worse5.771meV, warmup gain2.973meV below3meV; negative candidates, strict replay excluded; history archived | [Decision and custody](pcqm_k1_norm_exposure_100k/terminal_custody.md) |
| Do K1 Post-LN or GPTrans resistance improve matched100K controls? | Four trained arms accepted; both candidates NEGATIVE_UNDER_CONTRACT, controls CLOSED; four original bootstrap records NO_TRAIN. Complete history archived; strict replay excluded | [Decision and custody](pcqm_structural_bias_norm_100k/terminal_custody.md) |
| Does Pre-Norm AdaRMSNorm improve K1 against matched Pre-Norm BN? | Accepted40/40-pass pair; Ada is2.182meV worse and closes NEGATIVE_UNDER_CONTRACT, control CLOSED. Complete history archived; terminal RML evidence retained with strict replay exclusions; no model adoption | [Decision and custody](pcqm_k1_prenorm_norm_100k/terminal_custody_decision.md) |
| Do recovery-safe shared K1/GPTrans sessions improve local execution? | Synthetic NO_TRAIN diagnostic; exact update endpoints match, no stable compute speedup and short-session publication overhead rises; no full-epoch/quality/model promotion claim | [Session speed decision](family_session_execution_speed/terminal_decision.md) |
| Do block/bucket samplers improve the fixed-index input pipeline locally? | Completed execution-only diagnostic; reduced padding does not yield a stable throughput gain; no sampler/model adoption or quality claim | [Input pipeline decision](pcqm_input_pipeline/terminal_decision.md) |
| Does fused AdamW plus CPU layout speed up a real100K TRAIN stream? | Accepted local10ep speed diagnostic; joint pipeline time reduced24.13%; no development/accuracy/model promotion, scientific replay excluded | [Local speed result](pcqm_k1_fused_layout_speed/terminal_decision.md) |
| Does retained500K consistency pass the identical clean-BN nomination? | NEGATIVE_UNDER_CONTRACT; both true60epoch traces finalized, complete history archived, missing-reference replay exclusions retained | [Canonical custody](pcqm_k1_consistency_ablation_500k/README.md) |
| Does retained500K late clean training fit improve together with development fit? | Accepted NO_TRAIN endpoint diagnostic; train fit improves but late consistency development worsens, no unique causal verdict or promotion | [Clean-fit decision](pcqm_k1_clean_fit_generalization_500k/terminal_decision.md) |
| When does the retained500K consistency advantage change at matched exposure? | Accepted NO_TRAIN partial-stage analysis; middle-stage advantage reverses, no terminal/early-stop inference | [Paired trace analysis](pcqm_k1_consistency_stage_analysis/attempt_002/analysis_zh.md) |
| Is retained K1 BN improvement driven by outliers, and where is late loss? | Accepted NO_TRAIN50K saved-prediction description; middle-error net gains and high-Gap late loss, no causal module verdict | [BN row attribution](pcqm_k1_bn_row_attribution/analysis_zh.md) |
| What do all retained K1 modules, states and costs support as the next route? | Accepted NO_TRAIN complete local audit; fourteen frozen controls worsen, state/cost simplification prioritized conditionally, no adoption. PairToken 500K has two references: against the matched reference PairToken is 0.699 meV worse; the older +0.556 meV used a different scalar reference. Both stay in the original records | [Complete audit](pcqm_k1_complete_local_audit/analysis_zh.md) |
| Does fixed epoch49/60 parameter averaging rescue clean K1? | Accepted NO_TRAIN; equal endpoint average worsens selected-clean, true stepwise EMA unresolved | [Average decision](pcqm_k1_late_weight_average/terminal_decision.md) |
| Does dropout or repeated calibration explain frozen K1 BN error? | Accepted NO_TRAIN A100 diagnostic: dropout-enabled buffer estimation degrades clean inference; clean repeated passes are near-null; no new material mechanism nomination or model adoption | [BN mechanism decision](pcqm_k1_bn_mechanism_a100/terminal_decision.md) |
| What dominates retained K1 two-forward execution on A100? | Accepted NO_TRAIN execution diagnostic; two-forward overhead dominates loader differences in the bounded sample, native T4 and single-pass MAE remain unqualified | [A100 profile decision](pcqm_k1_colab_execution_profile/terminal_decision.md) |
| Does training-member BN recalibration improve the retained K1 500K predictor? | Accepted NO_TRAIN diagnostic:1.245meV full50K development gain with frozen learned parameters; nomination for separate qualification, no model adoption | [pcqm_k1_500k_bn_calibration](pcqm_k1_500k_bn_calibration/terminal_decision.md) |
| Is the composed500K K1 slot inactive or its training tail uniformly beneficial? | NO_TRAIN frozen diagnostic: slot deletion strongly worsens retained predictions; clean tail changes are heterogeneous; capacity/pretraining-scale causality unresolved | [decision](pcqm_k1_500k_bottleneck_diagnostic/terminal_decision.md) |
| Can fixed-fusion output distillation retain ensemble benefit in one K1? | Both40epoch students accepted NEGATIVE_UNDER_CONTRACT;0.433meV strong gain is below gate with bounds crossing zero; full traces/RML retained, strict replay excluded | [Distillation decision](pcqm_k1_fusion_distillation/terminal_acceptance/decision.md) |
| K1 fixed equal-blend transfer | NO_TRAIN accepted inference; 50K common-cohort fusion nomination and measured native cost; no adoption | [decision](pcqm_k1_consistency_fusion_transfer/terminal_decision.md) |
| Does three-pass FLAG robustness improve original K1 at fixed100K? | Accepted NEGATIVE_UNDER_CONTRACT; full history archived, strict replay excluded | [FLAG decision](pcqm_k1_flag/terminal_decision.md) |
| Does output consistency improve beyond matched two-pass dropout supervision? | Both40epoch arms accepted;1.529meV numerical gain below3meV; canonical RML and attribution retained, strict replay excluded | [Dropout pair decision](pcqm_k1_dropout_consistency/terminal_acceptance/decision.md) |
| Do accepted K1 dropout objectives have useful residual complementarity? | Accepted NO_TRAIN saved-prediction diagnostic; fixed equal blend nominated for separate qualification, no adoption | [Residual screen](pcqm_k1_consistency_residual_screen/terminal_decision.md) |
| Does K1 latent slot64->96 improve the fixed100K screen? | Accepted NEGATIVE_UNDER_CONTRACT; misses material gain gate; strict replay excluded; no scale-up | [Slot96 decision](pcqm_k1_slot_width96/terminal_decision.md) |
| Does retained K1 global return become negligible after mean readout? | Accepted observational NO_TRAIN diagnostic; magnitude remains substantial; causal utility unresolved | [K1 slot/readout](pcqm_k1_slot_readout_diagnostic/README.md) |
| What is the official PCQM4Mv2 valid MAE of the full K1 Muon B1024 x6 run? | Report only, one read of `official_validation`; no adoption, no selection | [Official valid report](pcqm_k1_full_official_valid_20261110/README.md) |
| Does hidden-matrix FP32 Muon beat AdamW on the same-job original K1 at 100K? | Strict closure COMPLETE; Muon POSITIVE_UNDER_CONTRACT at 100K; the 500K transfer closed POSITIVE_BELOW_GATE (-1.814 meV, gate 3 meV; [500K decision](pcqm_k1_muon_500k_20261106/decision.md)); no adoption | [K1 Muon 100K](pcqm_k1_muon_100k_20261106/README.md) |
| Does weight decay change GPTrans PairNorm 500K at initialization 43? | Strict closure COMPLETE; wd_low CLOSED, wd_high NEGATIVE_UNDER_CONTRACT; no adoption or successor | [PairNorm WD s43](pcqm_gptrans_pairnorm_wd_500k_s43/decision.md) |
| Does weight decay change GPTrans PairNorm 500K at initialization 44? | Strict closure COMPLETE; wd_low CLOSED, wd_high NEGATIVE_UNDER_CONTRACT; no adoption or successor | [PairNorm WD s44](pcqm_gptrans_pairnorm_wd_500k_s44/decision.md) |
| Can prediction-only routing realize expert Oracle headroom? | Accepted saved-prediction diagnostic; NO_TRAIN for a new prediction-only router, no model promotion | `pcqm_expert_oracle_feasibility/` |
| Does clean-input chemical auxiliary supervision improve GPTrans Gap? | Accepted endpoint and summary-only CPU terminal INCONCLUSIVE; full history archived, canonical desktop discovery; no adoption | [Chemical custody](pcqm_gptrans_chemical_aux/terminal_custody_decision.md) |
| Does bounded SSMA aggregation qualify beside original K1 V4? | Accepted accuracy attempt closed NEGATIVE_UNDER_CONTRACT; earlier cost-gated NO_TRAIN records remain historical; no successor | [K1 decision](pcqm_k1_local_mixing_clean_aux/kaggle3_accuracy_reconciliation_v1/terminal_decision.md) |
| How are legacy records translated without upgrading their evidence? | Historical custody only; raw-source gaps remain blocking, not zero or fabricated | [Migration custody](v5_legacy_evidence_migration/README.md) |
| What did the frozen K1-G/K1-R 100K screen establish? | Both routes closed; frozen reference retained under its own contract | [K1 variants](pcqm_k1_variants_100k/README.md) |
| How is frozen K1 trained and packaged for the full role? | Exact exposure and resumable artifact contract; used by the full comparison | `pcqm_k1_full/` |
| Which architecture family survives cheap elimination? | Track C complete; GPS9/GPS11-160 advance, TensorNet and EGNN eliminated | `qm9_architecture/` |
| Can bounded pure-2D pair-state repairs beat PairGPS2D? | R3 validation selected persistent EdgeState; its one-time QM9 test remains sealed | `top20_architecture_qm9/` |
| Which leaderboard-inspired architecture is feasible from scratch under 12 hours, and why did prior 2D+3D fusion fail? | Persistent EdgeState Structural GPS passed the three-seed 100K gate and is the sole repaired-2M scale-up candidate; the full-scale run has not started | `resource_bounded_architecture/` |
| Does the accepted architecture transfer to real molecules? | Two-SchNet precision fusion accepted at 100K scale | `pubchemqc100k_architecture/` |
| Can pure-2D PairGPS2D beat the fixed GPS7 plus GPS9 equal comparator? | It passed the matched validation-only stage; the test role remained sealed and no long run was authorized | `pubchemqc100k_architecture/` |
| What is the PCQM-only Gap ceiling of that architecture? | Track B complete; the four-encoder bounded fusion passed its fixed official-validation gate | `pcqm_route_b/` |
| What happened in the legacy PCQM-100K Kaggle architecture screen? | Closed; recurrent graph-state missed the frozen EdgeState comparator and is archived at commit `285e1dc`; it is not the current Kunshan line | `pcqm_gap_architecture/` |
| What is the fixed-contract GPTrans-T PCQM reference? | Kaggle2 seed-42 100K/50K V4 run mechanically accepted at 0.156627 eV; frozen for reuse but closed for 100K promotion | `pcqm_gptrans_t_100k_v4/` |
| Did GPTrans pair-update normalization pass its 100K mechanism screen? | Yes at the frozen 100K/50K shortlist gate; the later 500K transfer closed negative | `pcqm_gptrans_pair_norm_100k/` |
| Does centering GPTrans node-to-pair logits improve the fixed 100K screen? | The single-arm Kaggle3 attempt was cancelled; no scientific result, `INCONCLUSIVE` | `pcqm_gptrans_centered_logits_100k/` |
| Does centered-logit propagation beat a same-allocation GPTrans-T control on Kaggle1? | No; two 100K arms were accepted, but the 0.598 meV gain misses the 3 meV gate. RML terminal closure passed; both traces are excluded from replay by the frozen-reference qualification blocker | `pcqm_gptrans_centered_logits_100k_kaggle1_pair/` |
| Does a bond-angle channel help GPTrans-T after a distance channel is present? | No; same-job angle arm is 4.789 meV worse. Distance-only is 4.035 meV better than an older Kaggle1 pure-2D checkpoint on aligned rows, but that cross-job signal is contextual. Both training traces are excluded from replay; rejected code is in `archive` | `pcqm_gptrans_geometry_channels_100k_kaggle1/` |
| Does a persistent real-bond local path improve GPTrans-T with RWSE16 at fixed 100K? | No; the same-job local-edge arm gained 1.082 meV against RWSE16, below the 3 meV gate. Both terminal traces are replay-ready; rejected implementation history is archived | `pcqm_gptrans_local_inductive_bias_100k_kaggle1/` |
| Should a same-job GPTrans-T baseline be retrained for pair-memory readback? | No; both prospective arms closed `NO_TRAIN` before submission because the accepted V5 reference can be reused | `pcqm_gptrans_memory_value_100k_kaggle1_pair/` |
| Does pair-memory readback improve GPTrans-T on fixed 100K rows? | Same-job `memory_message` is 4.323 meV worse than `memory_value`; both arms closed and replay-excluded for missing per-epoch fields | `pcqm_gptrans_pair_memory_dual_100k_kaggle1/` |
| Does changing GPTrans-T input-table initialization improve the fixed 100K screen? | No; the same-job zero-parameter candidate was 1.269 meV worse, with no practical runtime gain. Accepted evidence is indexed here; implementation history is archived | `pcqm_gptrans_input_init_100k/` |
| What did the GPTrans PairNorm 500K runtime profile measure? | Bounded Kaggle3 T4 training-only throughput; no development or official role was read | `pcqm_gptrans_pair_norm_500k_profile/` |
| Which architecture wins the matched PCQM 500K V4 comparison, and is global attention useful? | K1 and GPTrans-T beat EdgeState; K1 leads but not materially, while matched local ablation rejects dense and sparse global attention | `pcqm_500k_v4_evidence/` |
| Does standalone GPTrans Pair Update Norm meet the matched 500K promotion gate? | No; 0.105728 eV on paired development rows is below the 0.003 eV gain floor; closed negative | `pcqm_gptrans_pair_norm_500k/` |
| Did the adapted GPTrans-T propagation core pass its historical 500K bridge? | Yes as pre-V4 context; it is not a reusable V4 reference | `pcqm_gptrans_t_500k/` |
| What contract defined the historical EdgeState304 500K comparator? | Frozen pre-V4 comparator protocol retained for provenance | `pcqm_edgestate304_500k/` |
| What is the status of the official-train K1/GPTrans-T full pair and fusion? | Integrated training/acceptance code; follow its dated recovery and evaluation evidence | `pcqm_k1_gptrans_full_fusion/` |
| Did full K1 continuation improve the selected model? | No; patience stop retained the source checkpoint | `pcqm_k1_full_convergence/` |
| Did full GPTrans-T continuation improve the selected model? | Yes on the consumed official-validation role; budget stop does not prove convergence | `pcqm_gptrans_full_convergence/` |
| Does decoupling PairToken relation values improve K1 at fixed 100K? | Point gates failed and strict replay gaps remain; route closed | `pcqm_k1_pair_value_100k/` |
| Does expanded feature denoising improve GPTrans-T at fixed 100K? | No observed gain; frozen source/optimizer mismatch excludes strict replay | `pcqm_gptrans_feature_denoising_100k/` |
| Does distance-angle Triangle EdgeState retain its gain at matched 500K? | Positive internal-development point nomination; separate V5 transfer review required | `pcqm_distance_angle_500k/` |
| Do accepted 500K predictions justify distance-only versus angle-only training? | Existing-prediction diagnostic accepted; component training closed `NO_TRAIN` without a strict 2D comparator or replay-qualified reference | `pcqm_geometry_component_attribution/` |
| Can a global 2D/geometry prediction blend improve the accepted EdgeState geometry arm? | Positive five-fold exploratory screen; no model promotion or Kaggle training release | `pcqm_geometry_reliability_gate/` |
| Does Xi'an Card2 reproduce full-model gradients across processes? | No; bounded audit closed after exact replay of 269 differing gradient fingerprints | `pcqm_xian_determinism/` |
| Can EdgeState Structural GPS transfer under a strict official PCQM4Mv2 protocol? | Full official-only baseline submitted; public reproduction passed a clean-clone audit and OGB review is pending | `pcqm_edge_state_full/` |
| Did the early full repaired-2M PairGPS2D attempt establish a model? | No; the run was stopped and superseded by the matched validation-only protocol | `pubchemqc_pair_gps_2d/` |
| Do GPTrans-T and Neural-Atom K1 with distance-angle geometry yield a useful 500K blend? | Positive OOF nomination evidence; V4 comparability gate not met, so no scale-up is authorized without a matched bridge | `pcqm_geometry_transfer_500k/` |
| Can a task-level PCQM Gap specialist beat the general model? | Yes on PCQM only; stays deterministically routed | `pcqm_gine_expert/` |
| Does scaling the repaired corpus to 2M help? | Yes on the general scopes; its pure-2D presets are the frozen Track A identity, while PCQM regresses | `repaired_2m_scaling/` |
| Do multiple pure-2D experts beat one? | Fixed two-expert ensemble is strongest but needs four passes | `multi2d_experts/` |
| Can repair fix a scaled corpus without refetching? | Yes; row ledger reconciles 3.4M source rows | `data_repair/` |
| Is ETKDGv3+MMFF worth its construction cost? | Yes; bare ETKDG rejected | `conformer_protocol/` |
| Can a student compress the expert ensemble? | No; external retention fails | `distillation/` |
| Which SchNet compute shape is efficient? | `176/160/6` at 78% params and 48% time | `schnet_arch/` |
| Does 1M continuation beat the 500K base? | Specialist only; no global promotion | `expansion_1m/` |
| How large is K1 100K initialization noise? | Init spread D 1.631 meV (keep the 3 meV gate; confirming a 1-3 meV result needs at least 2 inits per arm); 3-init ensemble gain 7.683 meV | [Terminal decision](pcqm_k1_init_noise_100k/terminal_decision.md) |
| Does peak LR 2e-4 help K1 100K? | NULL: mean change +1.295 meV against the init-noise baselines; closed NEGATIVE_UNDER_CONTRACT, no retry | [Terminal decision](pcqm_k1_lr2e4_100k/terminal_decision.md) |
| Does peak LR 8e-4 with 3-epoch warmup help K1 100K? | NULL: mean change +0.388 meV; closed NEGATIVE_UNDER_CONTRACT, no retry | [Terminal decision](pcqm_k1_lr8e4_warmup_100k/terminal_decision.md) |
| Does AdamW weight decay 0.05 help K1 100K? | NULL: mean change +0.616 meV; closed NEGATIVE_UNDER_CONTRACT, no retry | [Terminal decision](pcqm_k1_wd5e2_100k/terminal_decision.md) |
| Does bounded extremal readout improve K1 at 100K? | Candidate 3.333 meV worse, interval [+2.303, +4.320] meV excludes zero; NEGATIVE_UNDER_CONTRACT | [Decision](pcqm_k1_extremal_readout_100k/decision.md) |
| Does initial residual improve K1 at 100K? | Candidate 0.708 meV worse, misses the 3 meV gate; NEGATIVE_UNDER_CONTRACT | [Decision](pcqm_k1_initial_residual_100k/decision.md) |
| Does SAM improve K1 at 100K? | Candidate 2.834 meV worse, interval excludes zero; NEGATIVE_UNDER_CONTRACT, no rho sweep | [Decision](pcqm_k1_sam_100k/decision.md) |
| Does a 16x256 model beat 12x384 at a matched total budget (500K)? | 16x256 is 0.71 meV better, below the 3 meV gate; noncausal delivery experiment, no adoption | [Terminal decision](pcqm_single_model_total_budget/terminal_decision.md) |
| Does an equal-compute 2 x 20-pass K1 100K ensemble beat one 40-pass model? | No: ensemble 145.075 meV against 140.535 meV for the 40-pass single mean; NEGATIVE_UNDER_CONTRACT, nothing adopted | [Decision](pcqm_k1_short_ensemble_100k/decision.md) |
| How large is GPTrans PairNorm 500K initialization noise? | D 1.332 meV (3 meV gate stays, 1-2 meV 500K verdicts unresolved); 5-init ensemble gain E5 4.507 meV; NEGATIVE_UNDER_CONTRACT, nothing adopted | [Decision](pcqm_gptrans_pairnorm_init_noise_500k/decision.md) |

| Frozen-initialization and cohort-transfer control? | Local paired 100K candidate 6.185 meV better, 5.792 meV on the 500K cohort without retraining; cohort change alone does not explain the later contraction; no 500K release | `pcqm_gptrans_100k_transfer_control/` |
| Noisy Nodes 100K screen? | POSITIVE_UNDER_CONTRACT: 4.840 meV gain over the 0.156627 eV reference; the 500K transfer did not hold it | `pcqm_gptrans_noisy_nodes_100k/` |
| Noisy Nodes 500K transfer? | NEGATIVE_UNDER_CONTRACT: 1.812 meV gain misses the 3 meV gate | `pcqm_gptrans_noisy_nodes_500k/` |
| Noisy Nodes plus Pair Update Norm 100K screen? | POSITIVE_UNDER_CONTRACT: 9.382 meV gain over the 0.156627 eV reference; the 500K transfer retained 2.056 meV | `pcqm_gptrans_noisy_pair_norm_100k/` |
| Noisy Nodes plus Pair Update Norm 500K transfer? | NEGATIVE_UNDER_CONTRACT: 2.056 meV gain misses the 3 meV gate and matches K1 only within 0.048 meV | `pcqm_gptrans_noisy_pair_norm_500k/` |
| K1 and GPTrans residual reconciliation? | No training released: simple graph summaries explain little of the K1 versus GPTrans-T gain (largest correlation 0.026); coarse routing and added dense attention unsupported | `pcqm_k1_residual_reconciliation/` |
| Historical scale-transfer attribution? | Both direct 100K winners lost the 3 meV gain at 500K; selection and horizon fragility is the strongest explanation; immediate 100K-to-full promotion rejected | `pcqm_scale_transfer_attribution/` |
| Historical scale-transfer diagnostic? | NO_TRAIN, recorded POSITIVE_UNDER_CONTRACT; its 0.0078 eV projected 500K gain failed against the accepted 0.002056 eV, so the reassessment supersedes its claims | `pcqm_scale_transfer_diagnostic/` |
| Scale-transfer reassessment? | NO_TRAIN: the matched 500K early advantage mostly erodes, cause not isolated; STQS is not a calibrated predictor; no promotion | `pcqm_scale_transfer_reassessment/` |
| Frozen 500K readout probe? | INCONCLUSIVE for a readout-bottleneck cause: frozen mean-atom head shows no consistent advantage; no 500K retraining | `pcqm_gptrans_500k_frozen_readout/` |
| Does retained joint-model training fit transfer equally to the same development prefix at 100K/500K? | Accepted NO_TRAIN diagnostic; follow [STATUS](pcqm_scale_fit_retained/STATUS.md) and terminal decision, not the frozen preparation README. No causal scale or promotion claim | `pcqm_scale_fit_retained/` |
| Conditional-flow historical arm views? | NEGATIVE_UNDER_CONTRACT: readback 4.309 meV and recurrence 3.251 meV worse than the reference; no scaling or seeds | `pcqm_gptrans_conditional_flow_history/` |
| Historical flow ablation? | NEGATIVE_UNDER_CONTRACT: removing pair-to-node (2.657 meV) or pair recurrence (1.547 meV) worsens MAE; both paths are useful | `pcqm_gptrans_flow_ablation_100k/` |
| Frozen 100K weights on the 500K development cohort? | INCONCLUSIVE as a general cutoff: frozen 100K candidate 5.109 meV better on the 500K cohort, yet its 500K retraining gain was 1.140 meV | `pcqm_gptrans_frozen_transfer_probe/` |
| Does GFN2-xTB feature residual correction (C2) help the 2D stacker? | FAIL: under 0.2 meV within block, hurts on distant rows; closed NEGATIVE_UNDER_CONTRACT | `pcqm_c2_xtb_diagnostic/` |
| Does MC-dropout or snapshot averaging (C3) improve 500K GPT-T checkpoints? | MC-dropout K=32 passes on dev rows; snapshot averaging cancelled (snapshots not retained); closed NO_TRAIN | `pcqm_c3_checkpoint_space/` |
| Does C3 MC-dropout hold at full scale on the tail holdout? | NO EFFECT: 4-model ensemble 0.208 meV better, below the 1.0 meV bar; not adopted | `pcqm_c3_full_tail_20261123/` |
| Does a GPS++ MPNN match the 100K reference? | NEGATIVE_UNDER_CONTRACT: 3.09 meV worse than the frozen reference; no retry. Its `decision.md` still reads "Pending submission" (hash-bound, unedited); the final text is [audit_closure/decision.md](pcqm_gpspp_mpnn_100k_20261124/audit_closure/decision.md) with the [correction note](pcqm_gpspp_mpnn_100k_20261124/audit_closure/correction_note_20261124.md) | `pcqm_gpspp_mpnn_100k_20261124/` |
| Does a DFT distance auxiliary label (2D inference) help GPT-T? | Positive at 100K; INCONCLUSIVE at 500K (-0.14 meV), so nothing adopted and no tail score | `pcqm_gptrans_dft_distance_aux_20261121/` |
| Does full-scale weight decay 0.022 (C4) beat 0.05 on the tail holdout? | NO EFFECT: +0.256 meV (slightly worse), interval crosses zero | `pcqm_gptrans_full_wd_c4_20261123/` |
| Does the chemistry correction repay the 6K rows it costs (H1)? | FAIL: 94K plus chemistry is worse than the raw backbone; closed NEGATIVE_UNDER_CONTRACT | `pcqm_h1_heldout_budget/` |
| Does a 2D descriptor residual corrector help the 500K PairNorm backbones (P0)? | PASS on development-fit residuals only (about -4 meV locally); not model adoption; closed NO_TRAIN | `pcqm_pairnorm_residual_2d_p0/` |
| Does P0's corrector transfer to distant rows? | FAIL: its gain stays inside its own row block; closed NEGATIVE_UNDER_CONTRACT | `pcqm_residual_block_transfer/` |
| Does a 120K spread fit rescue the post-hoc 2D corrector? | FAIL: under 0.8 meV after the fit range, hurts unseen scaffolds; the corrector line is closed | `pcqm_residual_spread_fit/` |

`_closed/` holds branches that are settled and must not be rerun without a
materially new hypothesis. `_scripts/` holds entrypoints shared by more than one
experiment; single-use runners live with their experiment, at its directory root
(for example `pcqm_route_b/build_pcqm_route_b_1m.py`).

Experiment CLIs resolve paths from the [stage roots](../src/molgap/constants.py).

## Additional experiment records

- [pcqm_beyond_tgt_coord3d_500k_20261210](pcqm_beyond_tgt_coord3d_500k_20261210/decision.md)
- [pcqm_bridge_forest_diag_20261129](pcqm_bridge_forest_diag_20261129/decision.md)
- [pcqm_c1_passes40_500k_20261216](pcqm_c1_passes40_500k_20261216/decision.md)
- [pcqm_cutlass_gt_100k_20261118](pcqm_cutlass_gt_100k_20261118/decision.md)
- [pcqm_cutlass_gt_500k_20261118](pcqm_cutlass_gt_500k_20261118/decision.md)
- [pcqm_demol_capacity_depth_500k_20261130](pcqm_demol_capacity_depth_500k_20261130/decision.md)
- [pcqm_demol_cin_100k_20261118](pcqm_demol_cin_100k_20261118/decision.md)
- [pcqm_demol_cin_500k_chain_20261121](pcqm_demol_cin_500k_chain_20261121/decision.md)
- [pcqm_demol_cin_late_giveback_20261119](pcqm_demol_cin_late_giveback_20261119/decision.md)
- [pcqm_demol_cin_s43_100k_ims_20261120](pcqm_demol_cin_s43_100k_ims_20261120/protocol.md)
- [pcqm_demol_droppath_100k_20261125](pcqm_demol_droppath_100k_20261125/decision.md)
- [pcqm_demol_droppath_500k_20261126](pcqm_demol_droppath_500k_20261126/decision.md)
- [pcqm_demol_droppath_depth_100k_20261126](pcqm_demol_droppath_depth_100k_20261126/decision.md)
- [pcqm_demol_droppath_fast_500k_20261127](pcqm_demol_droppath_fast_500k_20261127/decision.md)
- [pcqm_demol_full_scale_bf16_ims_20261130](pcqm_demol_full_scale_bf16_ims_20261130/decision.md)
- [pcqm_demol_full_scale_ims_20261129](pcqm_demol_full_scale_ims_20261129/protocol.md)
- [pcqm_demol_full_scale_prep_20261129](pcqm_demol_full_scale_prep_20261129/decision.md)
- [pcqm_demol_fused_position_diag_20261127](pcqm_demol_fused_position_diag_20261127/decision.md)
- [pcqm_demol_ring_identity_100k_20261125](pcqm_demol_ring_identity_100k_20261125/decision.md)
- [pcqm_demol_scale_prep_500k_20261129](pcqm_demol_scale_prep_500k_20261129/decision.md)
- [pcqm_demol_shared_bond_rings_100k_20261126](pcqm_demol_shared_bond_rings_100k_20261126/decision.md)
- [pcqm_demol_wd_endpoint_100k_20261125](pcqm_demol_wd_endpoint_100k_20261125/decision.md)
- [pcqm_direction_screen_100k_20261114](pcqm_direction_screen_100k_20261114/decision.md)
- [pcqm_expert_diversity_diagnostics_20261129](pcqm_expert_diversity_diagnostics_20261129/README.md)
- [pcqm_fast_engine_200ep_ims_20261126](pcqm_fast_engine_200ep_ims_20261126/decision.md)
- [pcqm_fast_engine_500k_ims_20261125](pcqm_fast_engine_500k_ims_20261125/decision.md)
- [pcqm_gated_chebyshev_100k_20261126](pcqm_gated_chebyshev_100k_20261126/decision.md)
- [pcqm_geco_2d_100k_20261128](pcqm_geco_2d_100k_20261128/decision.md)
- [pcqm_gptrans_dft_input_p1_20261123](pcqm_gptrans_dft_input_p1_20261123/decision.md)
- [pcqm_gptrans_full_levers_20261115](pcqm_gptrans_full_levers_20261115/decision_CD.md)
- [pcqm_gptrans_l20_200ep_ims_20261127](pcqm_gptrans_l20_200ep_ims_20261127/decision.md)
- [pcqm_gptrans_p1_full_20261201](pcqm_gptrans_p1_full_20261201/decision.md)
- [pcqm_gptrans_real_tri_pair_500k_20261118](pcqm_gptrans_real_tri_pair_500k_20261118/decision.md)
- [pcqm_gptrans_width_500k_20261117](pcqm_gptrans_width_500k_20261117/decision.md)
- [pcqm_grit_spse_500k_20261118](pcqm_grit_spse_500k_20261118/decision.md)
- [pcqm_hardmol_backbone_100k_20261203](pcqm_hardmol_backbone_100k_20261203/decision.md)
- [pcqm_ims_newroutes_100k_20261128](pcqm_ims_newroutes_100k_20261128/decision.md)
- [pcqm_k1_devinput_speed_pair2_20261110](pcqm_k1_devinput_speed_pair2_20261110/decision.md)
- [pcqm_polar_h_replicate_500k_20261216](pcqm_polar_h_replicate_500k_20261216/decision.md)
- [pcqm_ppgn_sswl_500k_20261203](pcqm_ppgn_sswl_500k_20261203/decision.md)
- [pcqm_rank1_valence_paths_100k_20261203](pcqm_rank1_valence_paths_100k_20261203/decision.md)
- [pcqm_rank2_ez_stereo_100k_20261203](pcqm_rank2_ez_stereo_100k_20261203/decision.md)
- [pcqm_rank4_rand_smiles_100k_20261204](pcqm_rank4_rand_smiles_100k_20261204/decision.md)
- [pcqm_scaffold_interleave_diag_20261129](pcqm_scaffold_interleave_diag_20261129/decision.md)
- [pcqm_spectralpath_gramnet_500k_20261211](pcqm_spectralpath_gramnet_500k_20261211/decision.md)
- [pcqm_spectralpath_v2_500k_20261211](pcqm_spectralpath_v2_500k_20261211/decision.md)
- [pcqm_spectralpath_v2r2_500k_20261211](pcqm_spectralpath_v2r2_500k_20261211/decision.md)
- [pcqm_sswl_scale_500k_20261203](pcqm_sswl_scale_500k_20261203/decision.md)
- [pcqm_sswl_x_full_bf16_ims_20261204](pcqm_sswl_x_full_bf16_ims_20261204/decision.md)
- [pcqm_stage1b_matched_500k_20261202](pcqm_stage1b_matched_500k_20261202/decision.md)
- [pcqm_tgt_demol_3d_500k_20261205](pcqm_tgt_demol_3d_500k_20261205/decision.md)
- [pcqm_tgt_m1_full_hreg_ims_20261205](pcqm_tgt_m1_full_hreg_ims_20261205/decision.md)
- [pcqm_tgt_neural_dist_500k_20261204](pcqm_tgt_neural_dist_500k_20261204/decision.md)
- [pcqm_tgt_stage3_distill_500k_20261206](pcqm_tgt_stage3_distill_500k_20261206/decision.md)
- [pcqm_tgt_stage3_expbias_500k_20261206](pcqm_tgt_stage3_expbias_500k_20261206/decision.md)
- [pcqm_tgt_stage3_exrbf_500k_20261206](pcqm_tgt_stage3_exrbf_500k_20261206/decision.md)
- [pcqm_tgt_stage3_pairbridge_500k_20261206](pcqm_tgt_stage3_pairbridge_500k_20261206/decision.md)
- [pcqm_tgt_sub20m_500k_20261208](pcqm_tgt_sub20m_500k_20261208/decision.md)
- [pcqm_tree_view_corr_probe_20261129](pcqm_tree_view_corr_probe_20261129/decision.md)
- [pcqm_unified_graph_gt_100k_20261128](pcqm_unified_graph_gt_100k_20261128/decision.md)
- [pcqm_wave1_demol_blend_20261125](pcqm_wave1_demol_blend_20261125/decision.md)

## Evidence Contract

Every active experiment must satisfy this chain:

1. its row in this file points to the experiment directory;
2. the experiment `README.md` points to at least one dated decision owned by
   that directory;
3. the decision points to compact machine evidence such as `metrics.json`,
   `summary.json`, `acceptance.json`, or `manifest.json`;
4. remote submission and retrieval provenance stays under `platforms/` or the
   experiment's `STATUS.md`/`results/REMOTE_LOG.md`;
5. live state links to the decision and never copies its metrics.

`tests/test_repository_layout.py` checks that each experiment has an entry page and appears in this index.

## File roles inside an experiment

| File | Holds |
|---|---|
| `decision.md` | What the experiment concluded. The entry point. |
| `STATUS.md` | Live operational state of its remote jobs, when it has any |
| `results/REMOTE_LOG.md` | Finished remote rounds, so `CURRENT_STATE.md` need not restate them |
| `results/*.json` | Exact metrics behind the decision |

`CURRENT_STATE.md` lists only the live production identity, active or blocked
work, and pointers here for the rest.

Live status and the recommended model are in `CURRENT_STATE.md`; task order is in
`ROADMAP.md`. Compute-environment adapters are in `platforms/`.
# Accepted expert Oracle feasibility diagnostic

The desktop [expert Oracle feasibility study](pcqm_expert_oracle_feasibility/README.md)
contains the paper review, executed saved-prediction bounds and conditional
specialist plan. It closed NO_TRAIN for a new prediction-only router; the
diagnostic implementation/evidence are reusable, with no model promotion.

[Full-scale minus-tail K1 + GPT-T fusion](pcqm_full_minus_tail_fusion_20261113/protocol.md)
freezes the single-seed protocol before any result: both members train on rows
[0, 3,250,000) and are scored once on the permanent tail holdout.

[GPT-T multi-hop edge](pcqm_gptrans_multihop_edge_20261112/README.md)
closed FAIL at the 500K tail gate (E2, candidate mean 107.801 meV vs 104.94);
only the closure record is on this branch, the evidence is on its experiment branch.
- [pcqm_tgt_325m_s2s3_colab_20261207](pcqm_tgt_325m_s2s3_colab_20261207/decision.md)
