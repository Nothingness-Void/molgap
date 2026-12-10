# Decision: Stage 3 Frozen-M1 32-Dim Pair-Feature Residual Bridge (500K)

- **Experiment**: `pcqm_tgt_stage3_pairbridge_500k_20261206`
- **Verdict**: **`REJECT` (`CLOSED_NO_FURTHER_BRIDGE_VARIANTS`)**
- **Closed on**: `2026-12-06`
- **Inference contract**: **100% pure-2D** (zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1` (`3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` were never read or scored.

## Summary of Measured Outcomes (50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256, 20 Passes)

Both arms ran full 20 passes under strict FP32 (`allow_tf32=False`) on local RTX 5060 (0 CU) while Kaggle 3 remained queued >4.5h.

| Arm | Bridge Dropout | `bridge_norm_ge3_dev` | `K=1` (meV) | `Δ K=1` vs `93.571` [95% CI] | `K=8 m1-only` (meV) | `Δ K=8` vs `91.159` [95% CI] | `hard10` (vs `320.41`) | `r(M3)` | `OOF([M3, arm])` | Verdict |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---|
| Baseline `M3_molmean_s015_sample` | — | — | `93.571` | — | `91.159` | — | `320.41` | `1.000` | `91.159` | Reference |
| `E1_bridge_drop03` | `0.3` | `1.81` | `92.610` | `−0.961 [−1.207, −0.711]` | `91.503` | `+0.344 [+0.111, +0.593]` | `321.95` (`+1.54`) | `0.981` | `90.907` | **NEUTRAL/WORSE** |
| `E2_bridge_drop00` | `0.0` | `3.91` | `92.571` | `−1.000 [−1.372, −0.627]` | `91.975` | **`+0.816 [+0.508, +1.135]`** | `322.60` (`+2.19`) | `0.966` | `90.753` | **FAIL** (`> +0.36`) |

- **Direct exposure-bias ablation (`E2 - E1` at `K=8 m1-only`)**: **`+0.471 [+0.237, +0.707] meV`**!
- **6-model blend check**: Adding `E1` to the 5-model blend (`DeMol + GPT-T + M3 + C1 + DeMol3D = 88.759 meV`) yields `88.758 meV` (`−0.001 meV`, zero ensemble value).

## Failure-Mode Attribution

- **Root cause (`continuous_m1_feature_exposure_bias`)**: Directly confirmed the preregistered exposure-bias hypothesis. Removing dropout on the `M1` pair bridge doubled bridge norm (`1.81 -> 3.91`), drove `train_gap_l1` lower (`56.6 -> 53.0 meV`), and worsened `K=8` dev MAE by `+0.471 [+0.237, +0.707] meV` (`91.503 -> 91.975`). Even with `Dropout(0.3)`, the continuous `M1` pair channel reduces stochastic `K=8` conformer diversity (`k8_minus_k1 = −1.11` vs `−2.41 meV`) and slightly degrades `K=8` MAE (`+0.344 meV`) while adding zero gain to the multi-family blend.
- **Closure ruling**: Per preregistered stop rule, close the `M1` pair-bridge family and do not include in 3.25M training.
