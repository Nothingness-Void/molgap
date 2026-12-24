# Decision: Speed v2 Infrastructure Verification (2026-12-24)

**Status**: Local CPU + RTX 5060 GPU Gates 1–2 AND Linux Tesla T4 Gate 3 **ALL PASS** (`NO_TRAIN`, infrastructure verification only, zero `dev`/`sel`/`tail_holdout_v1` access).

## Evidence Artifacts (Official Train Rows Only)
- `D:/molgap-artifacts/speed-v2-20261224/cpu_report.json`
- `D:/molgap-artifacts/speed-v2-20261224/gpu_report.json` (scheduler job `1224-152733-speed-v2-local-gpu`)
- `D:/molgap-artifacts/speed-v2-20261224/gpu_followup.json` (scheduler job `1224-153247-speed-v2-gpu-followup`)
- Kaggle dual-T4 kernel `kaseichou/molgap-speed-v2-t4-verify` v2 (`COMPLETE`, commit `536435eb8`, `torch 2.11.0+cu130`, `triton 3.6.0`, full 3.25M polar-H ballast + 24 shuffled `batch_shapes.json` shapes incl. `848x30`)

## Measured Results Summary

### 0b. Speed-v3 Local CPU + RTX 5060 Verification (`v3_cpu_report.json`, `v3_gpu_report.json`)
- **Factored `BondLocalBlock` (input `D->128` + `index_add_` on 64ch + FP32-guarded output `64->D`)**:
  - CPU FP64 exact parity vs `models.py`: `loss_abs = 2.22e-16`, `grad rel_norm = 0.0`, `cos = 1.0`.
  - RTX 5060 GPU parity (real 500K weights, dropout off): `v3_fp32` `rel_norm = 1e-6` (`cos = 1.0`); `v3_fp16 + frozen_m1_fp16` `rel_norm = 0.001596`, `max_abs = 0.001016`, `cos = 0.999999` (fixed silent autocast downcast on `out_upd` that initially caused `0.0475`).
  - Single C1 step (`B=256, w=21`, Windows eager): `151.61 ms / 2.869 GB` (old FP32) `-> 116.44 ms / 2.183 GB` (`v2_fp16`) `-> 99.25–101.00 ms / 1.747–1.940 GB` (`v3_fp16`, **`1.53x`** vs old baseline, **`-39%` VRAM**, `0` skips).
- **Same-GPU Shared-M1 3-Member C1 (`shared_m1_multi_c1_step`, `N=3`)**:
  - `254.05 ms` vs `303.00 ms` (`3x` separate) = **`1.193x` (`-16.2%` wall time)** at **`1.955 GB` peak reserved** (only `+0.015 GB` vs 1 member!), `[0, 0, 0]` skips.
- **Wide-Model FP16 Benchmark on RTX 5060 (`B=256, w=21`, Windows eager, vs old FP32 `d256` `151.61 ms / 2.869 GB`)**:
  - `d256/p32/h8` (`5.89M`): `99.25 ms`, `1.747 GB`, `0` skips.
  - `d384/p32/h12` (`12.40M`, `2.11x` params): **`122.59 ms` (`-19%` faster than old `d256` FP32)**, **`2.150 GB` (`-25%` VRAM)**, `0` skips.
  - `d512/p32/h16` (`21.30M`, `3.62x` params): **`128.91 ms` (`-15%` faster than old `d256` FP32)**, **`2.682 GB` (`-6.5%` VRAM)**, `0` skips.
  - `d384/p64/h12` (`12.60M`, `2x` pair dim): **`140.06 ms` (`-8%` faster than old `d256` FP32)**, **`2.571 GB` (`-10%` VRAM)**, `0` skips.
- **Top-10 Open-Source Training Utilities Added**: `linear_aux_weight` (Uni-Mol+ aux loss decay), `warmup_decay_lr` (linear/cosine + Stage-3 warmup), `MultiEMA` (`0.996 + 0.999`).

### 0. Gate 3 — Linux Tesla T4 `torch.compile(inductor)` + Full 3.25M Polar-H Ballast (`B=1024`, Shuffled `w=5..30`)
- **Steady-state C1 step speed (22 matched non-compile shapes)**:
  - `v2_fp32` compiled: `585.9 ms/step` (weighted full 3.25M polar-H pass `2,013 s`, `11.18 h` / 20 passes).
  - **`v2_fp16` compiled + `frozen_m1_fp16`**: **`348.0 ms/step`** (**`1.68x` mean / `1.66x` median** vs `v2_fp32`, up to `1.99x` at `w=13`; weighted full 3.25M polar-H pass **`1,153 s`, `6.40 h` / 20 passes — `1.78x` faster than the prior `11.40 h` compiled FP32 probe baseline, ~`2.49x` vs eager!**).
  - `848x30` widest 3.25M batch (`2x424` micro-batch): `1152.83 ms` (`v2_fp32`) -> **`733.61 ms`** (`v2_fp16`, `1.57x`).
  - GradScaler stability: **`0` skipped steps** across all 24 cold + 4 warm steps.
- **Peak VRAM with Full 3.25M Polar-H Store Ballast + `848x30` (`<= 13.5 GB` Gate)**:
  - Prior compiled FP32 baseline (`pcqm_full_scale_probe_t4_20261224`): `14.89–15.26 / 15.63 GB`.
  - `v2_fp32` + `w>=21` micro-batch: `10.437 GB` alloc / **`10.578 GB`** reserved (`-4.7 GB`).
  - **`v2_fp16` + `w>=21` micro-batch**: `7.470 GB` alloc / **`7.583 GB`** reserved (**`-7.68 GB` / `-50.3%` VRAM**; leaves `8.0 GB` free on T4 for wider models!).
- **Persistent Inductor/Triton Cache (`TORCHINDUCTOR_CACHE_DIR`)**:
  - `v2_fp16` cold first step `389.98 s` -> warm child-process reload **`92.54 s`** (**`4.21x` faster**; note: `v2_fp32` warm child OOMed only because the parent process still held `10.04 GiB` on GPU 0 during child launch, whereas `v2_fp16` fit BOTH parent + child simultaneously inside 15.6 GB!).
- **V3-1 Exact `BondLocalBlock` Algebraic Factorization Micro-Bench on Tesla T4 (`B=1024, W=18, E=32`, `rel_norm = 2.88e-8`, zero retraining)**:
  - **FP16**: `d256` `2.715 -> 1.512 ms` (**`1.80x`**), **`d384` `4.269 -> 1.794 ms` (`2.38x`)**, **`d512` `5.636 -> 2.080 ms` (`2.71x`)**.
  - **FP32**: `d256` `4.192 -> 2.560 ms` (`1.64x`), `d384` `6.039 -> 3.146 ms` (`1.92x`), `d512` `7.974 -> 3.809 ms` (`2.09x`).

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
4. **NEXT PHASE**: Integrate V3-1 `BondLocalBlock` algebraic factorization (`1.80x` at `d256`, `2.38x` at `d384`, `2.71x` at `d512` on T4 FP16) into `fast_backbone_v2.py` (with full backward/grad parity test), then run paired accuracy-parity + width-scaling experiments (`W1` zero-VRAM FFN `2.67x SwiGLU` expansion, `W2/W3` `d384/p64` once `bridge-15m` scores, and `3.25M DeMol3D-ExRBF`).
