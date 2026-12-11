# pcqm_tgt_sub20m_500k_20261208 - preregistered 500K fast-screen

**Question.** At <= 19.5M single-model parameters and < 1.0 ms/mol pure-2D inference (batch 256, FP32, pre-built graph,
RTX 5060), does any arm beat `C1_exrbf_frozen` K=1 = **91.676 meV** (500K dev) by >= 2.18 meV (<= **89.5 meV**)?

**Data.** Train rows [0, 500,000), dev rows [500,000, 550,000), same fixed cohort as `pcqm_tgt_neural_dist_500k_20261204`.
`tail_holdout_v1`, `official_valid`, `test_dev`, `test_challenge` are never read. Seed 42, batch 256, AdamW, EMA 0.999,
FP16 autocast + GradScaler for training; dev evaluation is strict FP32 with no `pos` (dev inputs are stripped of 3D fields).

**Arms** (exact dimensions in `train_config.json`; counts from `verify_local.json`).
| Arm | Stages | Pipeline |
|---|---|---|
| A1_bigA_tri | stage1 -> stage3 (S3_A1_M2) | d384 p64 L13 + triangle on odd blocks + angle head -> existing M2_sigma015 (Expected-RBF input) |
| A2_bigA_tri_share | stage1 -> stage3 (S3_A2_M2) | A1 plus the last 6 blocks run twice (shared weights, tail embedding) |
| U1_unified_loop | unified | one trunk: pass 0 (12 blocks, triangle on odd blocks) pure-2D distances -> pass 1 (18 blocks) gap with Expected-RBF input |
| S1_smallA + S2_bigB | stage1, stage2 -> stage3 (S3_smallA_bigB) | 3.07M front + 15.5M back; S2_bigB_sigma020 is the paired sigma ablation |

**Training-only signals.** DFT coordinates feed the distance CE, the bond-angle head (cos of i-k-j for bonded pairs, weight 0.1)
and U1/S2 noisy-DFT inputs. None exists at inference; `max_abs_diff_mutated_pos_ev` in `gate3_exrbf.json` must be < 1e-4.

**U1 curriculum (60 passes).** Pass 1 sees noisy DFT distances (sigma 0.15, nu 1, normalized) for 50% of molecules in
passes 1-35, annealed linearly to 0% by pass 50, then 100% detached pass-0 probabilities. Loss = gap L1 + 0.5 dist CE (pass 0)
+ 0.25 denoise CE (pass 1) + 0.1 angle.

**Learning rate.** 1e-3 for S1_smallA (baseline recipe); 7e-4 for the d384 arms (width scaling by ~1/1.5). Not tuned; no evidence yet.

**Readout.** `final_ema.pt` only. `best_ema.pt` is diagnostic and never selects a model. Headline = `mae_k1_single_meV`
in `gate3_exrbf.json` (K=1, deterministic, M1 in eval mode, same definition as C1).

**Gates.**
- Mechanical: total inference params (and total with the angle head) <= 19,500,000; latency < 1.0 ms/mol; pure-2D invariance; front unchanged in Stage 3.
- Stage 1 reference (M1_molmean, 5.87M): mae_ge4 0.3848 A, mae_all 0.2136 A, ce_pair 1.0848. A front that does not improve mae_ge4 is reported as no distance gain.
- Promote to the 3.25M scale-up: K=1 <= 89.5 meV and mechanical gates pass. Stop: K=1 > 91.676 meV after Stage 3.
- No early-stop policy from partial curves. A paired arm (A1 vs A2; S2 sigma .15 vs .20) is the only causal comparison; U1 and S are controls.

**Order.** wave1a (A1|A2) -> wave1b (U1|S1) -> wave1c (S2|S2 sigma .20) -> wave2_s3 for completed pairs. Each submission needs a prior review.
