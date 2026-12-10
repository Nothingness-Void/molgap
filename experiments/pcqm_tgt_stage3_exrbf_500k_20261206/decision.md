# Decision: Stage 3 Differentiable Expected-RBF + Entropy/Std & Unfrozen M1 (500K)

- **Experiment**: `pcqm_tgt_stage3_exrbf_500k_20261206`
- **Verdict**: **`NEUTRAL_STANDALONE / UTILITY_KEEP_FOR_K1_AND_BLEND`**
- **Closed on**: `2026-12-06`
- **Inference contract**: **100% pure-2D** (zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1` (rows `3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` were never read or scored.

## Summary of Measured Outcomes (50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256, 20 Passes)

Both arms completed 20/20 passes cleanly on Kaggle 3 Dual-T4 (`nvoid912/molgap-tgt-s3-exrbf-t4x2-500k`, `kernel_id=149855163`, `0 CU`) and were evaluated against canonical `M3_molmean_s015_sample` (`91.159 meV` `K=8 m1-only`, `93.571 meV` `K=1`).

| Arm | `K=1` (meV) | `Δ K=1` vs `93.571` [95% CI] | `K=8 m1-only` (meV) | `Δ K=8` vs `91.159` [95% CI] | `hard10` (meV, vs `320.41`) | `r(M3)` | `OOF([M3, arm])` | `OOF(4-model)` (vs 3-model `89.842`) |
|---|---:|---|---:|---|---:|---:|---:|---:|
| Baseline `M3_molmean_s015_sample` | `93.571` | — | `91.159` | — | `320.41` | `1.000` | `91.159` | `89.842` (3-model) |
| **`C1_exrbf_frozen`** | **`91.676`** | **`−1.895 [−2.274, −1.497]`** | `91.208` | `+0.049 [−0.249, +0.360]` | `319.20` (`−1.21`) | `0.969` | **`90.551` (`−0.608`)** | **`89.265` (`−0.577`)** |
| `C2_exrbf_unfrozen` (`lr_m1=0.02×, β_kl=1`) | `91.682` | `−1.889 [−2.277, −1.482]` | `91.175` | `+0.016 [−0.282, +0.329]` | `318.14` (`−2.27`) | `0.968` | `90.486` (`−0.673`) | `89.190` (`−0.652`) |

### `C2` vs `C1` Paired Audit & M1 Drift Redlines
- `C2 - C1`: `K=1 = +0.006 [−0.117, +0.128] meV`, `K=8 = −0.033 [−0.147, +0.079] meV` (statistically zero gain; fails `<= −0.505 meV` threshold while adding `+65%` training wall time: `766 s/pass` vs `465 s/pass`).
- `C2` M1 drift audit PASSED all redlines: `Δmae_ge4 = −0.00189 Å` (`0.3848 -> 0.3829`, limit `<= +0.02`), `Δce_pair = +0.0177` (limit `<= +0.05`), train-dev gap widening `+0.283 meV` (limit `<= +5.0`).

## Attribution & Deployment Ruling

1. **Analytical Expected-RBF replaces 90% of Monte Carlo sampling variance at `K=1`**: Single-pass deterministic inference drops **`−1.895 meV`** (`93.571 -> 91.676 meV`, clearing the `<= 92.57 meV` K=1 gate by `0.89 meV`).
2. **At `K=8`, marginal Expected-RBF ties discrete sampling (`+0.049 meV`, NEUTRAL)** because `K=8` discrete sampling already integrates out most single-draw variance, whereas Expected-RBF removes concrete multi-modal distance peaks; consequently `C1` and `M3` have distinct error profiles (`r = 0.969`, `C1` wins `hard10` by `−1.21 meV`) and blend strongly (`90.551 meV`, `−0.608 meV`).
3. **Unfreezing `M1` (`C2`) is rejected**: KL-anchored low-LR unfreezing avoids collapse but delivers virtually zero gain (`−0.033 meV`) at `1.65×` compute cost. Keep `M1` frozen in 3.25M Stage 3; retain `C1` as a fast `K=1` pure-2D option and complementary Stage 3 ensemble head.
