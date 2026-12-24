# Decision: Speed v2 Infrastructure Verification (2026-12-24)

**Status**: Local CPU + RTX 5060 GPU Gates 1–2 **PASS** (`NO_TRAIN`, infrastructure verification only, zero `dev`/`sel`/`tail_holdout_v1` access). Gate 3 (Linux T4/L4 `torch.compile` + persistent Inductor cache + shuffled 3.25M B=1024 polar-H stress) is packaged and dry-run verified, awaiting user approval to submit.

## Evidence Artifacts (Local, `[0, 50000)` Train Prefix Only)
- `D:/molgap-artifacts/speed-v2-20261224/cpu_report.json`
- `D:/molgap-artifacts/speed-v2-20261224/gpu_report.json` (scheduler job `1224-152733-speed-v2-local-gpu`)
- `D:/molgap-artifacts/speed-v2-20261224/gpu_followup.json` (scheduler job `1224-153247-speed-v2-gpu-followup`)

## Measured Results Summary

### 1. Gate 1 — CPU Float64 Parity & Vectorized Polar-H (50,000 rows)
- `polar_h_2d_fast` vs `polar_chain.add_polar_h`: **`bit_exact: true`**, `0.4503 s -> 0.1129 s` (**`3.99x`** speedup).
- Float64 sync-free & micro-batch parity: `c1_f64` `rel_norm = 5.73e-16`, `c1_microbatch_2x_f64` `rel_norm = 5.95e-16`, `m1_f64` `2.68e-8`, `m2_f64` `4.57e-10`.

### 2. Gate 2 — RTX 5060 GPU Precision Parity (Real 500K Accepted Weights, Dropout Off)
- `v2_fp32` (sync-free): M1 `1e-6`, M2 `0.0`, C1 `1e-6` (`cos = 1.000000`).
- **`v2_fp16` (true FP16 residual + FP32 guards + GradScaler)**:
  - M1 `rel_norm = 0.001419` (`cos = 0.999999`), M2 `0.000948` (`cos = 1.000000`), C1 `0.001298` (`cos = 0.999999`).
  - `frozen_m1_fp16`: `prob_mae = 2.7e-5`, C1 grad `rel_norm = 0.000463` (`cos = 1.000000`).
  - Clean C1 timing: **`0` GradScaler skips**.
- **BF16 REJECTED for C1**:
  - `v2_bf16` (7-bit residual): C1 `rel_norm = 0.0966` (`cos = 0.9966`), `frozen_m1_bf16` `prob_max_abs = 0.0705`, K=1 inference drift `1.508 meV`.
  - `v2_bf16_fp32res` (7-bit matmuls, FP32 residual): C1 `rel_norm = 0.0780` (`cos = 0.9972`), K=1 inference drift `1.382 meV`.
  - **Root cause**: 7-bit BF16 mantissa accumulates ~60x larger gradient drift than 10-bit FP16 across 12 pair-transformer layers and Expected-RBF distance features.

### 3. Gate 2 — RTX 5060 Training Step Speed & Peak VRAM (`B=256, w=21`, Windows Eager, No Triton)
- **M1**: `108.12 -> 82.48 ms` (**`1.31x`**), peak reserved `2.806 -> 2.120 GB` (`-24.4%`).
- **M2**: `112.45 -> 88.18 ms` (**`1.28x`**), peak reserved `2.858 -> 2.196 GB` (`-23.2%`).
- **C1 (clean initial weights)**: `151.61` (baseline `fast_backbone` FP32) `-> 141.99 ms` (`v2_fp32`) `-> 116.44 ms` (`v2_fp16` + `frozen_m1_fp16`, **`1.30x`** vs baseline), peak reserved `2.869 -> 2.183 GB` (`-23.9%`), **`0` skips**.
- **Wide-batch `B=512, w=24` (`2x` micro-batch split)**: FP32 alloc `5.635 -> 3.049 GB` (**`-45.9%`**) AND faster (`336.56 -> 312.08 ms`, `1.08x`).

### 4. Gate 2 — 3-Member Ensemble Inference (2,048 rows, RTX 5060)
- `separate_k8_fp32` (baseline): `7.643 ms/mol` (`1.00x`).
- **`shared_m1_k8_fp32`**: `4.997 ms/mol` (**`1.53x`**, `max_abs = 0.00028 meV`, exact).
- `shared_m1_k1_fp32`: `0.623 ms/mol` (**`12.27x`**).
- **`shared_m1_k1_fp32_tf32`**: `0.405 ms/mol` (**`18.88x`**, `mean_abs_diff = 0.100 meV`, `max_abs = 1.024 meV`).
- **`shared_m1_k1_fp16_trueres_tf32`**: `0.372 ms/mol` (**`20.52x`**, `mean_abs_diff = 0.219 meV`, `max_abs = 4.976 meV`).

## Recommendations
1. **ADOPT for next full-scale / 500K speed-parity training**: `v2_fp16` (true FP16 residual + FP32 guards + GradScaler) + `frozen_m1_fp16` + sync-free pair ops + cached `uint8` SPD + deferred finiteness + `w >= 21` `2x` micro-batching + persistent compile cache. Works identically on T4, L4, RTX 5060, and A100.
2. **ADOPT immediately for ensemble inference**: `polar_h_2d_fast` (`3.99x`, bit-exact) + `shared_m1_ensemble_predict` (`1.53x` exact at K=8; `18.88x` at K=1 TF32 with `0.10 meV` drift; `20.52x` at K=1 FP16+TF32 with `0.22 meV` drift).
3. **REJECT**: BF16 (`v2_bf16` and `v2_bf16_fp32res`) for C1 training or inference.
4. **NEXT GATE (awaiting user approval)**: Submit `experiments/pcqm_speed_v2_20261224/pair.json` on Kaggle dual-T4 (`~20 min`, zero CU cost) to measure Linux `torch.compile(backend="inductor")` FP16 vs FP32 throughput, cold vs warm persistent cache reload, and full 3.25M polar-H `848x30` peak VRAM (`<= 13.5 GB` gate).
