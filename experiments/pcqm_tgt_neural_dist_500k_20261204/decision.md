# Decision: Two-Stage Pure Neural Distance Distribution -> Noisy-3D Pretrained Gap Predictor (500K)

- **Experiment**: `pcqm_tgt_neural_dist_500k_20261204`
- **Trajectory**: `T-pcqm-tgt-neural-dist-500k-20261204`
- **Verdict**: **`KEEP` (`POSITIVE_UNDER_CONTRACT`)**
- **Closed on**: `2026-12-05`
- **Primary winner arm**: `M3_molmean_s015_sample` (Stage 1 `M1_molmean` + Stage 2 `M2_sigma015` + Stage 3 frozen stochastic `sample`-mode finetuning)
- **Inference contract**: **100% pure-2D** (zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev`, and `test_challenge` were untouched.

## Summary of Measured Gate Outcomes (50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256)

All three serial preregistered hard gates **PASSED**, and **4/4 Stage 3 arms** beat the `<= 97.97 meV` Gate 3 pass threshold by wide margins.

### Gate 1 — Stage 1 Pure-2D 64-Bin Distance Distribution (`M1`, 60 passes, dual T4, 6.004 wall-h)
- `M1_molmean` (**PASS**): 50K dev `mae_ge4 = 0.3848 Å` (`−26.98%` vs topological lookup `0.5270 Å`, gate `>= 20%`), `mae_all = 0.2136 Å` (`−36.49%`), `ce_pair = 1.0848`; 4,980-molecule RDKit ETKDG comparison: `mae_ge4 = 0.3057 Å` vs ETKDG `0.4729 Å` (`−35.3%`), contact AUC `0.9751` vs ETKDG `0.8639`, contact recall `59.27%` vs ETKDG `34.14%`.
- `M1_softbin` (**PASS**): 50K dev `mae_ge4 = 0.3780 Å` (`−28.27%` vs lookup), `mae_all = 0.2102 Å` (`−37.48%`), `ce_pair = 1.6202`; 4,980-molecule ETKDG comparison: `mae_ge4 = 0.3002 Å`, contact AUC `0.9731`, contact recall `60.05%`.

### Gate 2 — Stage 2 Noisy-DFT Pretrained Gap Predictor (`M2`, 50 passes, dual T4, 4.786 wall-h)
- `M2_sigma015` (**PASS**): clean DFT dev MAE **`56.931 meV`** (gate `<= 85.0 meV`), zero-distance control `291.128 meV`, shuffled-distance control `715.269 meV`, 3D-usage margin `+234.196 meV` (gate `>= 5.0 meV`).
- `M2_sigma020` (**PASS**): clean DFT dev MAE **`59.728 meV`**, zero-distance `361.228 meV`, shuffled `622.430 meV`, usage margin `+301.500 meV`.
- Zero-shot `M1 -> M2` diagnostic (before Stage 3 adaptation): `M1_molmean -> M2_sigma015` `112.773 meV`, `M1_softbin -> M2_sigma015` `114.732 meV`.

### Gate 3 — Stage 3 Frozen-Stochastic `M1 -> M2` Finetuning & Pure-2D Inference (20 passes each, 2 dual-T4 sessions, 2.789 + 2.861 wall-h)

| Arm | Preregistered `K=8` Headline (`m1+m2` dropout, meV) | `K=8` `m1`-only dropout (meV) | `K=1` single (meV) | Delta vs 500K `GPTrans-T` (`101.972`) [95% CI] | 5-Fold OOF 3-Model Blend (`DeMol+GPT-T+TGT`, vs `95.852`) | Residual `r` (`GPT-T / DeMol`) | `K=8` Distance Spread (Å) | Verdict |
|---|---:|---:|---:|---|---:|---|---:|---|
| **`M3_molmean_s015_sample`** | **`91.855`** | **`91.159`** | `93.571` | **`−10.118 [−10.741, −9.509]`** | **`90.351` (`−5.500`)** | `0.862 / 0.867` | `0.194` | **PASS (Winner)** |
| `M3_softbin_s015_sample` | `92.387` | `91.943` | `94.858` | `−9.585 [−10.232, −8.945]` | `90.426` (`−5.426`) | `0.847 / 0.852` | `0.248` | PASS |
| `M3_molmean_s020_argmax` | `94.449` | `93.501` | `93.265` | `−7.523 [−8.201, −6.842]` | `91.286` (`−4.566`) | `0.840 / 0.837` | `0.194` | PASS |
| `M3_softbin_s020_argmax` | `94.523` | `93.587` | `94.539` | `−7.449 [−8.135, −6.775]` | `91.209` (`−4.643`) | `0.835 / 0.832` | `0.248` | PASS |

### Hard-Slice Breakdown (50K Dev, Headline `K=8` meV)

| Slice (n) | 500K `GPTrans-T` | 500K `DeMol` | `M3_molmean_s015_sample` | `M3_softbin_s015_sample` |
|---|---:|---:|---:|---:|
| `non_aromatic` (12,711) | `147.68` | `142.17` | `133.90` | **`133.47`** |
| `cooh` (4,822) | `147.21` | `140.93` | `128.55` | **`127.80`** |
| `tertiary_amine` (5,712) | `165.29` | `156.05` | **`149.11`** | `149.56` |
| `ring_ge7` (1,047) | `161.14` | `150.00` | `134.55` | **`132.63`** |
| `hard10` (5,000) | `391.70` | `343.11` | `321.04` | **`317.96`** |

### Latency & Measured Cost
- Tesla T4 batch-256 pure-2D latency (`M3_molmean_s015_sample`): `K=1` `0.497 ms/mol`, `K=8` `4.163 ms/mol`. Local RTX 5060 batch-256: `K=1` `0.316 ms/mol`, `K=8` `2.612 ms/mol`, peak VRAM `0.231 GB` (faster than 8-core CPU RDKit ETKDG `3.96 ms/mol`).
- Total measured cloud cost across all 4 dual-T4 Kaggle sessions: **`16.440 wall-h`** (`32.879 T4-h`).

## Scope Limits & Next Allowed Actions
- Single seed (`seed = 42`) at 500K scale; full-scale 3.25M transfer to `tail_holdout_v1` is not yet measured and requires a separate full-scale contract.
- Consistent design lessons carried into 3.25M planning: (1) sharp posterior `M1_molmean` beats blurred `M1_softbin` on overall MAE (`−0.53 / −0.78 meV`); (2) tighter `M2_sigma015 + train_dist_mode=sample` beats `M2_sigma020 + argmax` by `2.14–2.59 meV`; (3) `K=8` with `M1`-only stochasticity (`M2.eval()`) consistently beats `M1+M2` dropout by `0.44–0.70 meV`.
- Next allowed actions: (1) run a fast local 100K probe testing direct hydrogen geometry feed (`T1–T4`) from Stage 1 into Stage 2 before freezing the 3.25M architecture; (2) plan separately authorized 3.25M full-scale A100 promotion.
