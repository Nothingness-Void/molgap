# Decision: Two-Stage Pure Neural Distance Distribution (`M1_molmean`) -> 3D-Augmented `DeMolCIN` (`DeMol3D`, 500K)

- **Experiment**: `pcqm_tgt_demol_3d_500k_20261205`
- **Trajectory**: `T-pcqm-tgt-demol-3d-500k-20261205`
- **Verdict**: **`KEEP_STANDALONE_PASS / SECONDARY_325M_CANDIDATE`** (Standalone Gate 3 **PASS** on both seeds, Condition **E1 PASS**, Condition **E2** `-0.70 meV` shy of strict `-1.0 meV` auto-promotion gate -> prioritize `3D-GPTrans-T` first at 3.25M, keep `DeMol3D` as secondary cross-family ensemble candidate).
- **Closed on**: `2026-12-06`
- **Inference contract**: **100% pure-2D** (zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1` (`3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` were untouched.

## Summary of Measured Gate Outcomes (50K Dev `[500000, 550000)`, FP32, Batch 256)

### Gate 2 — Stage 2 Noisy-DFT Pretraining (50 Passes, Kaggle 2 Dual-T4, 0 CU)
- **`D3_full` (`(a)+(b)+(c)+(d)`, 6.34M params, 6.15h)**: **PASS** — clean DFT dev MAE **`62.540 meV`** (`<= 80.0`), zero-distance `431.78 meV`, shuffled `1047.54 meV`, 3D usage margin **`+369.24 meV`** (`>= 5.0`), zero-shot `M1 -> DeMol3D` **`108.11 meV`** (better than `TGT M2_sigma015`'s `112.77 meV`). Zero alignment failures.
- **`D3_local` (`(a)+(b)+(d)`, no through-space `(c)`, 5.67M params, 5.64h)**: **FAIL** — clean DFT dev MAE **`93.547 meV`** (`> 80.0`), proving non-bonded through-space 3D attention is indispensable for `DeMol3D`.

### Gate 3 — Stage 3 Frozen-Stochastic `M1 -> DeMol3D` Finetuning (`D3_full` Seeds 42 & 43, 20 Passes, Kaggle 2 Dual-T4, 0 CU)

| Seed | `K=1` (meV) | **`K=8 m1-only` (Headline, meV)** | `K=8 m1+m2` (meV) | `Δ` vs Pure-2D `DeMol` (`97.428`) [95% CI] | `r(M3)` / `r(C1)` | `OOF([M3, D3])` (`E1` vs `91.302`) | `OOF(4-mod)` (`E2` vs `89.842`) | `OOF(5-mod w/ C1)` | Standalone Gate 3 |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| **Seed 42** | `95.245` | **`92.684`** | **`92.548`** | **`−4.744 [−5.294, −4.176]`** | `0.929 / 0.917` | **`89.541` (`−1.761`, PASS)** | `89.143` (`−0.699`) | `88.759` | **PASS** |
| **Seed 43** | `95.212` | **`92.958`** | **`92.801`** | **`−4.470 [−5.029, −3.910]`** | `0.929 / 0.917` | **`89.652` (`−1.650`, PASS)** | `89.216` (`−0.626`) | `88.815` | **PASS** |
| **2-Seed Avg** | — | **`92.534`** | **`92.404`** | — | — | **`89.537`** | `89.150` | **`88.763`** | **PASS** |

- **Hard chemistry slices (`seed 42`, `K=8 m1-only`)**: `tertiary_amine = 146.55 meV` (beats `M3`'s `148.02` by `−1.47 meV`!), `non_aromatic = 134.41`, `cooh = 130.56`, `ring_ge7 = 138.19`, `hard10 = 325.99`.
- **Pure-2D latency (Tesla T4, B=256)**: `K=1 = 0.467 ms/mol`, `K=8 = 3.946 ms/mol`, `k8` distance spread `0.194 Å` (`>= 0.15`).

## 3.25M Promotion Ruling & Attribution

- **Cross-family diversity is real (`r(M3) = 0.929`)**: A 2-model 3D-backbone blend (`M3 + DeMol3D = 89.541 meV`, `−1.761 meV`) already beats the entire 3-model blend (`DeMol + GPT-T + M3 = 89.842 meV`).
- **Strict preregistered promotion gate (`S` OR `E1 AND E2`)**: `S = False` (`92.68 > 91.16`), `E1 = True` (`−1.76 <= −1.50`), `E2 = False` (`−0.70 > −1.00`, missing by `0.30 meV`).
- **Decision**: Prioritize `3D-GPTrans-T` (`M2 -> M3`) as the primary 3.25M A100 backbone; keep `DeMol3D` (`D3_full`) as the highest-diversity secondary 3.25M ensemble architecture once the primary 3.25M backbone is landed.
