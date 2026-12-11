# Decision: Sub-20M Pure-2D Capacity Screen (500K)

- **Experiment**: `pcqm_tgt_sub20m_500k_20261208`
- **Verdict**: **`STOP` (`NEGATIVE_UNDER_CONTRACT`)**
- **Closed on**: `2026-12-11`
- **Inference contract**: pure-2D for every arm (`max_abs_diff_mutated_pos_ev` 0.8e-6 to 1.3e-6 eV, below 1e-4).
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev` and `test_challenge` were never read.
- **User decision (2026-12-11)**: `S3_A2_M2` (A2 Stage 3) is not run. The A1 versus A2 pair stays incomplete and the experiment is stopped on the data below.

## Measured outcomes (dev rows [500000, 550000), seed 42, 500K, final EMA 0.999)

Headline is `mae_k1_single_meV` from `gate3_exrbf.json`. Reference `C1_exrbf_frozen` K=1 = **91.676 meV**; promote line **<= 89.5 meV**.

| Arm | Params at inference | K=1 (meV) | vs C1 (meV) | ms/mol (T4, FP32) | Promote |
|---|---:|---:|---:|---:|---|
| `S3_A1_M2` (A1 front + M2) | 19,374,621 | 93.129 | +1.453 | 0.761 | no |
| `U1_unified_loop` | 18,645,369 | 92.690 | +1.014 | **1.156** | no (latency > 1.0 ms) |
| `S3_smallA_bigB` | 18,526,421 | 91.450 | -0.226 | 0.576 | no |
| `S3_smallA_bigB_sigma020` | 18,526,421 | 91.873 | +0.197 | 0.543 | no |
| `S3_A2_M2` (A2 front + M2) | n/a | not run | n/a | n/a | n/a |

None of the four evaluated arms reached 89.5 meV. The best arm missed the line by 1.95 meV. Parameter and pure-2D checks passed for all four; `U1` failed the 1.0 ms/mol latency gate at 1.156 ms/mol (T4 timing, not the RTX 5060 gate hardware).

Stage 1 front halves (`mae_ge4`, reference `M1_molmean` 0.3848 A): `A1_bigA_tri` 0.3805 (`gate1` PASS), `A2_bigA_tri_share` 0.3805 (`gate1` PASS; Stage 3 not run by user decision), `S1_smallA` 0.3963, `U1` pass-0 0.3817. Stage 2 back halves passed `gate2`: `S2_bigB` clean-DFT MAE 53.278 meV, `S2_bigB_sigma020` 54.883 meV.

Cost: 7 Kaggle Dual-T4 kernels, 47.27 h measured process wall (94.54 device hours). `U1` needed two pause/resume cycles (wave1b, `wave1b_u1_r1`, `resume2`).

## Failure-mode attribution

- **Wider front did not carry to the gap.** `A1` lowers `mae_ge4` by 4.3 mA (1.1%) against `M1_molmean`, yet Stage 3 is 1.45 meV worse than C1. This is consistent with the front-half 3D-distance error not being the binding limit at 500K; no ablation separates this from the alternatives below.
- **Confounds.** Width, triangle update, angle head, FP16 training (C1 used FP32) and an untuned learning rate changed together, so the cause is not isolated (`confounded_change`). `A2` only matches `A1` at Stage 1 (`mae_ge4` 0.3805 both); the A1 versus A2 weight-sharing comparison has no Stage 3 result.
- **Unified loop.** `U1` is 1.0 meV above C1 and over the latency limit, so the single-trunk route also fails the screen.
- **Small front + big back** is within +-0.23 meV of C1 (single seed, no CI); this is noise-scale, not a gain.
- `best_ema.pt` curves (for example `U1` 90.19 meV at pass 28) are diagnostic only and were not used for selection.

Closes the sub-20M capacity route at 500K; `C1_exrbf_frozen` stays the pure-2D pipeline. No scale-up is justified.
