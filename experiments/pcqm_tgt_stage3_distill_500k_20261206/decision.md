# Decision: Stage 3 Privileged Clean-DFT M2 Feature Distillation (500K)

- **Experiment**: `pcqm_tgt_stage3_distill_500k_20261206`
- **Verdict**: **`REJECT` (`NEGATIVE_UNDER_CONTRACT`)**
- **Closed on**: `2026-12-06`
- **Inference contract**: **100% pure-2D** (zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1` (rows `3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` were never read or scored.

## Summary of Measured Outcomes (50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256, 20 Passes)

Both arms completed all 20/20 passes on Kaggle 1 Dual-T4 (`nothingnessvoid/molgap-tgt-s3-distill-t4x2-500k`, `kernel_id=149846651`, `0 CU`) and saved `completion.json`, `train_log.jsonl`, and `final_ema.pt`. The cloud post-training `assert_pure2d(..., rtol=0, atol=0)` check failed with `9.54e-7` cuBLAS non-determinism under `deterministic=False`; both final checkpoints were retrieved and evaluated locally on RTX 5060 under strict FP32 (`allow_tf32=False`), confirming clean pure-2D invariance (`max_abs_diff = 4.77e-7` / `7.15e-7` under mutated `pos`).

| Arm | `λ_feat` | `K=1` (meV) | `K=8 m1-only` (meV) | `Δ K=8` vs Baseline `91.159` [95% CI] | `hard10` (meV, vs `320.41`) | Residual `r` vs `M3` | `OOF([M3, arm])` | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Baseline `M3_molmean_s015_sample` | `0.0` | `93.571` | `91.159` | — | `320.41` | `1.000` | `91.159` | Reference |
| `M3_distill_l05` | `0.5` | `94.063` | `91.704` | **`+0.545 [+0.347, +0.751]`** | `322.22` (`+1.81`) | `0.988` | `91.182` | **FAIL** (`> 91.66`) |
| `M3_distill_l20` | `2.0` | `94.278` | `91.968` | **`+0.809 [+0.585, +1.036]`** | `322.77` (`+2.36`) | `0.984` | `91.150` | **FAIL** (`> 91.66`) |

All five hard chemistry slices (`non_aromatic`, `cooh`, `tertiary_amine`, `ring_ge7`, `hard10`) degraded monotonically as `λ_feat` increased from `0.0 -> 0.5 -> 2.0`.

## Failure-Mode Attribution

- **Root cause (`representation_mismatch_overfit`)**: Forcing the Stage 3 student (receiving noisy `M1` predicted distances) to match the final pair representation of the frozen clean-DFT `M2` teacher on training rows pulls Stage 3 away from noise-tolerant gap estimation and toward memorizing clean-DFT teacher features that are unreachable from noisy `M1` inputs on dev molecules.
- **No replication justified**: Both arms crossed the `> 91.66 meV` preregistered fail threshold with 95% CIs strictly positive and near-unit residual correlation (`r = 0.984–0.988`) with the baseline. Route directly to archive; do not include in 3.25M full-scale training.
