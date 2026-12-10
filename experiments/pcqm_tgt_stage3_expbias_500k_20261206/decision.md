# Decision: Stage 3 Exposure-Bias Calibration (`T_ge3 = 2.15` vs `M1 Dropout 4x`, 500K)

- **Experiment**: `pcqm_tgt_stage3_expbias_500k_20261206`
- **Verdict**: **`REJECT` (`NEGATIVE_UNDER_CONTRACT`)**
- **Closed on**: `2026-12-06`
- **Inference contract**: **100% pure-2D** (all calibration strictly training-only; `T = 1.0` and all 49 `M1` dropout modules verified restored to `0.10` before every dev eval and Gate 3).
- **Protected roles**: `tail_holdout_v1` (`3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` were never read or scored.

## Summary of Measured Outcomes (50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256, 20 Passes)

Both arms were calibrated on a 4K-strided train/dev local probe before training so `M1_cal(train)` matched `M1(dev)` `sample_mae_ge4 ≈ 0.421 Å` (and for `D2`, `ce_pair = 1.090 vs 1.106` and `ece_15 = 0.037 vs 0.036` with `SPD 1-2` MAE `0.0414 Å` well below the `0.046 Å` veto line). Because Kaggle 1 Dual-T4 remained queued >2h, `D2_drop_p040` ran full 20 passes on local RTX 5060 (0 CU) and `D1_temp_ge3_215` ran full 20 passes on Colab L4 (`4.33 CU`, auto-stopped immediately after retrieval), both under strict FP32.

| Arm | `K=1` (meV) | `Δ K=1` vs `93.571` [95% CI] | `K=8 m1-only` (meV) | `Δ K=8` vs `91.159` [95% CI] | `K=8` Draw Spread (meV) | `hard10` (vs `320.41`) | `r(M3)` | `OOF([M3, arm])` | Verdict |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Baseline `M3_molmean_s015_sample` | `93.571` | — | `91.159` | — | `21.91` | `320.41` | `1.000` | `91.159` | Reference |
| `D1_temp_ge3_215` (`SPD>=3 T=2.15`) | `94.957` | `+1.386 [+1.163, +1.603]` | `92.315` | **`+1.156 [+0.878, +1.438]`** | `17.69` | `326.80` (`+6.39`) | `0.975` | `91.154` | **FAIL** (`> +0.36`) |
| `D2_drop_p040` (`M1 p=0.40`) | `93.133` | `−0.437 [−0.783, −0.094]` | `92.617` | **`+1.458 [+1.140, +1.787]`** | **`9.49`** | `331.11` (`+10.70`) | `0.965` | `90.984` | **FAIL** (`> +0.36`) |

## Failure-Mode Attribution

- **Root cause (`3d_channel_discounting_under_synthetic_noise`)**: Artificially degrading frozen `M1` during Stage 3 training (either via `SPD >= 3` logit temperature inflation or via `4×` `M1` dropout scaling) causes `M3` to discount the 3D distance channel rather than learn robust 3D inference. The smoking gun is `draw_spread_k8_sample_m1_only_dropout_meV`: it drops from `21.91 meV` (baseline) to `17.69 meV` (`D1`) and collapses to `9.49 meV` (`D2`), while `hard10` (conformationally flexible molecules most dependent on 3D geometry) worsens by `+6.39` to `+10.70 meV`.
- **Actionable 3.25M takeaway**: Do NOT inject synthetic training-time `M1` temperature or elevated dropout in 3.25M Stage 3. Exposure bias is naturally reduced by 6.5× Stage 1 data scale (already observed in our 3.25M `M1+H-reg`: train `ce_pair = 0.875` vs 500K `0.733`).
