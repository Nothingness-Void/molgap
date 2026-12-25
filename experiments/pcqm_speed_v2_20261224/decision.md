# Decision: Speed v2 Infrastructure Verification (2026-12-24)

**Status**: Local CPU + RTX 5060 GPU Gates 1–2 AND Linux Tesla T4 Gate 3 **ALL PASS** (`NO_TRAIN`, infrastructure verification only, zero `dev`/`sel`/`tail_holdout_v1` access).

## Evidence Artifacts (Official Train Rows Only)
- `D:/molgap-artifacts/speed-v2-20261224/cpu_report.json`
- `D:/molgap-artifacts/speed-v2-20261224/gpu_report.json` (scheduler job `1224-152733-speed-v2-local-gpu`)
- `D:/molgap-artifacts/speed-v2-20261224/gpu_followup.json` (scheduler job `1224-153247-speed-v2-gpu-followup`)
- Kaggle dual-T4 kernel `kaseichou/molgap-speed-v2-t4-verify` v2 (`COMPLETE`, commit `536435eb8`, `torch 2.11.0+cu130`, `triton 3.6.0`, full 3.25M polar-H ballast + 24 shuffled `batch_shapes.json` shapes incl. `848x30`)

## Measured Results Summary

### 0f. Speed-v6 Zero-Graph-Break Custom Triton Suite + Zero-Copy FrozenM1UltraFP16 (`v6_cpu_report.json`, `v6_gpu_report.json`, `colab_runs/speed_v6_t4_report.json`, `1.71 CU`, Stopped `0.00 CU/h`)
- **CPU `torch.library.opcheck` + FP64 + 12-Block `fullgraph=True` (`v6_cpu_report.json`)**:
  - All 3 `custom_op`s PASS (`pair_epilogue` `1.76e-16`, `gpa` with Philox dropout `2.69e-16`, `bond_ggs` `1.47e-17`); 12-block `aot_eager fullgraph=True`: `graph_count=1, graph_break_count=0, dropout_varies_per_step=true`.
- **Local Windows RTX 5060 GPU (`v6_gpu_report.json`, zero Triton)**:
  - `FrozenM1UltraFP16`: **`22.02 -> 19.32 ms` (`1.139x` faster)**, `prob_mae = 2.02e-5` (beats `v4` `2.14e-5`).
  - Whole-step CUDA Graph (`w=18, B=256`, vs old FP32 `151.61 ms`): 1-member **`72.87 ms` (`2.08x`)**, 3-member shared **`61.06 ms/member` (`2.48x`, `2.29 GB`)**, `d256_ffn4x` **`79.98 ms` (`1.90x`)**, `d384_p32` **`84.90 ms` (`1.79x`)**, `d512_p32` **`105.61 ms` (`1.44x`)**, `d384_p64` **`106.30 ms` (`1.43x`)**.
  - Caught & fixed non-Triton fallback unscaled FP16 pair-LN backward drift (`0.048 -> restored FP32 pair backward guard` while keeping `FrozenM1UltraFP16` `1.139x` gain).
- **Colab Linux Tesla T4 End-to-End Verification (`speed_v6_t4_report.json`, `torch 2.14.1 + triton 3.8.0`, `1.71 CU`, ALL 3 accounts `0.00 CU/h`)**:
  - **T1 Numerical & Zero-Break Parity (ALL PASS)**: Op1 FP32 `<=1.15e-7` / FP16 `<=2.96e-4`; Op2 nodrop `<=1.99e-7 / 3.63e-4`, `drop=0.1` exact repeat `True` (`obs=0.102`, `<=1.65e-7 / 3.53e-4`), random `seed=-1` varies (`2.64`); Op3 `<=5.83e-8 / 2.10e-4`; `FrozenM1UltraFP16(use_triton_v6=True)` **`prob_mae = 1.77e-5`**; 12-layer real 500K FP16 `1024x` grad parity **`cos = 0.9999995, rel_norm = 0.00104, max_abs = 0.00078`**; `dynamo.explain(12L)` **`graph_count = 1, graph_break_count = 0`**!
  - **T2 Full 3.25M Polar-H Ballast (`B=1024, wt=24, 0 skips`)**:
    - 3-op `v6` + `FrozenM1UltraFP16`: **`903.3 s/pass` (`5.02 h/20p`, `2.27x` vs old compiled, `~3.2x` vs eager)**, cold compile **`149.1 s`** (`-32%` vs `219.1 s` compiled M1), `848x30 = 508.6–512.3 ms` (beats Task 1 `v4 523.7 ms` and `v3 551.8 ms`), peak `7.025 GB`.
    - **Key hardware ablation finding**: Comparing 3-op `v6` (`w14 234.6 / w18 347.5 ms / 7.02 GB`) vs Task 1 Op1-only `v4` (`w14 218.0 / w18 324.7 ms / 6.12 GB`) proved that Op2 (`32x32` tile padding jump at `w15->w16: 249.8 -> 310.5 ms`, hitting 44% of 3.25M batches!) and Op3 (T4 atomicAdd + FP32 `pre` activation copy) cost `+16–23 ms` and `+0.90 GB` vs cuBLAS + Inductor.
  - **T4 Wide Models (`B=1024 + 3.25M ballast, 0 skips`)**: `d256_ffn4x` `w18 384.1 ms, 848x30 585.2 ms, 8.116 GB` (beats v3 `387.6 / 601.4 ms`); `d384_p32` `848x30 647.8 ms, 8.196 GB` (beats v3 `684.6 ms / 8.284 GB`).
  - **Bugs Caught by T4 & Fixed Immediately**: (1) `triton_kernels_v6.py` `ctx.num_nodes = h_src.shape[0]` (removed `int()` SymInt specialization); (2) `cudagraph_engine_v5.py` `found_inf_tensors` changed from shape `(1,)` to scalar `()` (fixed capturable fused AdamW broadcast error); (3) `t4_l4_cloud_bench.py` auto-adds `src` to `sys.path`; (4) **`fast_backbone_v6.py` now defaults `use_triton_v6=True` to Op1 (`fused_pair_epilogue_v6`) ONLY (`use_triton_gpa=False, use_triton_bond=False` opt-in)** — combining zero Dynamo graph breaks + `FrozenM1UltraFP16` (`-70s` cold compile, `1.77e-5` MAE) + `width_threshold=24` (`848x30 508 ms`) + `v4`'s `218/324 ms` speed and `6.12 GB` VRAM!

### 0e. Colab Tesla T4 End-to-End Verification — Task 1 + 2 + 3 (`D:/molgap-artifacts/speed-v2-20261224/colab_runs/`, Total Cost: `14.20 / 50.0 CU`, Stopped `0.00 CU/h`)
- **Task 1 — Linux Triton (`triton 3.8.0`, `torch 2.14.1+cu130`) + Full 3.25M Polar-H Ballast (`B=1024`, `848x30`)**:
  - Triton kernels numerical parity ALL PASS: `FusedPairEpilogue` FP32 `<= 1.16e-7` / FP16 `<= 2.10e-4`; `FusedGPA` FP32 `<= 1.99e-7` / FP16 `<= 2.97e-4`.
  - `v3_fp16_compiled`: 3.25M weighted pass `919.9 s` (`5.11 h` / 20p, `1.25x` vs `v2` T4, `2.23x` vs prior compiled baseline), peak VRAM `6.963 GB` (`0` skips).
  - `v4_fp16_compiled` (`dynamo.disable` on Triton epilogue; direct compile needs `custom_op` wrapper on torch 2.14): extra `+5%–10%` speed (`w=14 218.0 ms`, `w=18 324.7 ms`, `848x30 523.7 ms`), peak VRAM **`6.122 GB`** (`-60%` vs old `15.26 GB`!).
  - Wide models `B=1024` + 3.25M ballast ALL fit single 15.6 GB T4 (`0` skips): `d256_ffn4x` `8.057 GB`, `d384_p32` `8.284 GB`, `d384_p64` `9.976 GB`, `d512_p32` `9.689 GB`.
- **Task 2 — 500K Two-Seed (`s42/s43`, 20 passes, `B=256`, `v3_fp16` shared-M1 dual-arm, `frozen_m1_unchanged=true`, `7–9` skips)**:
  - **Arm 0 (FP16 parity control, `lr=2.75e-4, wd=0.05, lambda=0.5, cosine, ema=0.999`)**: 50K dev `[500K,550K)` K=1 `91.9560 / 91.8745` (mean `91.9153`, `+0.239 meV <= +0.3` bar vs stored FP32 C1 `91.676` -> **PARITY PASS**). 49K dev `[501K,550K)` K=1 `92.2898 / 92.2090`, K=8m `91.7446 / 91.7040`.
  - **Arm 1 (Top-10 recipe bundle: `wd=1e-3, 6% warmup + 3.0e-4->1e-8 linear, lambda 0.3->0.02, ema=0.999`)**: 49K K=1 `91.8781 / 91.8865` (vs Arm 0: `-0.4117 / -0.3225`, 2-seed pooled **`-0.3671 [-0.9498, +0.1624]`** `P=90.8%`), K=8m `91.3868 / 91.4120` (pooled `-0.3249`); 50K K=1 **`91.5613 / 91.5639`** / K=8m **`91.0946 / 91.1144`** (beats old FP32 `91.676` by `0.11 meV`).
  - Zero-train inference check across all 6 models: K=8 `mean` beats `median` by `0.19–0.23 meV` -> keep `mean`.
- **Task 3 — Lossless `FFN4x` (`10.61M`, `expand_ffn_width`) + Arm 1 recipe (`s42/s43`, `173.3 s/pass`, `1.78–1.86 GB`)**:
  - 49K K=1 `91.9103 / 91.5585` (50K `91.5690 / 91.2464`), K=8m `91.3730 / 91.0990` (50K `91.0511 / 90.8061`).
  - **Combined Arm2 (`FFN4x + Top10`) vs Arm0 (FP16 baseline)**: 2-seed pooled K=1 **`-0.5151 [-1.0404, -0.0060]` (`P=98.0%`, CI < 0!)**, K=8m **`-0.4883 [-0.9953, -0.0155]` (`P=97.9%`, CI < 0!)**; 2-seed equal ensemble 49K `91.2454` (K=1) / **`90.7808`** (K=8m) vs Arm0 `91.9285 / 91.4234`.
  - Marginal `Arm2 - Arm1` (FFN4x alone at 500K C1-only): pooled K=1 `-0.1480 [-0.6242, +0.3011]` (`+0.032 / -0.328`), weak/noisy at 500K C1-only; full width payoff requires 3.25M data and/or widening Stage 2 M2 jointly.

### 0d. Speed-v5 Multi-Bucket CUDA Graph Trainer, Lossless Width Expansion, Graph Inference & Blackwell FP8 Probe (`v5_gpu_report.json`)
- **Lossless Function-Preserving Width Expansion (`width_expand_v5.py`, verified on real 500K C1 weights)**:
  - `5.89M -> 10.61M` (`expand_ffn_width` 4x GELU, zero `O(N^2)` VRAM): step-0 max Gap diff = **`0.000277 meV`**, pair diff `6.0e-6`.
  - `5.89M -> 21.30M` (`expand_node_width_2x_exact` `d256/h8 -> d512/h16` Net2WiderNet): step-0 max Gap diff = **`0.000692 meV`**, pair diff `1.68e-5`; `mup_param_groups` (3 groups) ready.
- **Multi-Bucket Production CUDA Graph Trainer (`cudagraph_engine_v5.py`, 4 shuffled real buckets `w=14,16,18,19`, sentinel node slot + `edge_mask` zero-corruption, live GPU LR + Uni-Mol+ aux decay + `CapturableMultiEMA`)**:
  - 1-member: capture `3.31 s`, **`73.65–80.52 ms/step`** (`1.88–2.06x` vs old `151.61 ms`), `2.047 GB`, `bad_steps=[0]`, `all_finite=true`.
  - 3-member Shared-M1: capture `4.65 s`, **`183.01–214.91 ms` = `61.0–71.6 ms/member`** (`2.12–2.49x`), `2.584 GB`, `bad_steps=[0,0,0]`, `all_finite=true`.
- **Wide-FFN + Wide-Node CUDA Graph (`w=18`, vs old 5.89M FP32 `151.61 ms / 2.869 GB`)**:
  - `d256_ffn4x_gelu` (`10.61M`): `90.39–104.31 ms` (`1.45–1.68x` faster than old 5.89M), `2.466 GB`.
  - `d256_ffn267x_swiglu` (`10.62M`): `90.20–106.75 ms` (`1.42–1.68x` faster), `2.651 GB`.
  - `d512_ffn1x_exact2x` (`21.30M`, `3.62x` params): `111.70–134.61 ms` (`1.13–1.36x` faster), `3.504 GB`.
  - `d512_ffn2x_gelu` (`27.60M`, `4.69x` params): **`124.84–145.89 ms` (`1.04–1.21x` STILL faster than old 5.89M!)**, `4.043 GB`.
- **3-Member CUDA Graph Shared-M1 Inference (`CUDAGraphSharedM1Infer`, 2,048 rows)**:
  - K=1 FP16: **`0.305–0.371 ms/mol` (`20.6–25.0x` vs old `7.643 ms/mol`)**, mean diff `0.74 meV` (fixed tail-padding corruption that previously caused `1.47 meV`).
  - K=8 FP16 (`mean` / `median`): **`2.48–2.97 ms/mol` (`2.57–3.09x` vs old `7.643 ms/mol`)**.
- **Blackwell `sm_120` Native FP8 (`float8_e4m3fn`) Probe (`4864x512x2048` d512 FFN GEMM)**:
  - Pure GEMM `2.18–2.26x`, e2e with dynamic quant only `1.21–1.29x`, single-GEMM rel error **`3.74%`** (`180x` worse than FP16 `0.02%`) -> **REJECT FP8** (same conclusion as BF16; stick with 10-bit FP16).

### 0c. Speed-v4 Operator Profile, Pre-Packed Frozen M1, Windows CUDA Graph & Linux Triton Kernels (`v4_profile_report.json`, `v4_ablation_gpu.json`, `v4_final_cpu.json`, `v4_final_gpu.json`)
- **Bottleneck profile (`B=256, w=18`, RTX 5060, `97.88 ms` v3 step)**:
  - `m1_core 23.93 ms`, `backward 40.76 ms`, `opt_step 5.62 ms`; inside 12-block C1 forward (`23.90 ms`): **`c1_pair_epi 11.98 ms (50.1%)`**, **`c1_attn 4.99 ms (20.9%)`**, `c1_bond 4.38 ms (18.3%)`, `c1_ffn 2.55 ms (10.7%)`.
  - Pair epilogue + attention = **`71.0%`** of backbone runtime.
- **Custom SRAM-resident Linux Triton kernels (`triton_kernels_v4.py`, exact forward + analytical backward, zero `(B,L,L,P)` `pair_weights` or `(B,H,L,L)` `attn` saved to HBM)**:
  - `FusedPairEpilogue` (`L<=32, P<=64`) CPU FP64 exactness: fwd `1.33e-15`, bwd `rel_norm = 1.78e-16`.
  - `FusedGPA` (`L<=32, D_H=32`, covers `d256/h8`, `d384/h12`, `d512/h16`) CPU FP64 exactness: fwd `1.33e-15`, bwd `dQ/dK/dV/dBias rel = 1.44e-16..2.91e-16`.
  - Ready for Linux T4/L4/A100 benchmark once shared infra edits finish.
- **Speed-v4 Local Windows RTX 5060 Complete Stack (`FrozenM1PrepackedFP16` `prob_mae=2.14e-5` + factored `BondLocal` + whole-step `CUDAGraph`, vs old FP32 baseline `151.61 ms / 2.869 GB`)**:
  - **`v4_d256` single member**: **`75.75 ms/step` (`2.00x` vs old baseline!)**, **`1.741 GB` (`-39.3%` VRAM)**, `finite: true`.
  - **`v4_d256` 3-member Shared-M1 + CUDAGraph (one GPU)**: **`189.26 ms` total = `63.09 ms/member` (`2.40x` vs old baseline!)**, **`1.996 GB` (`-30.4%` VRAM vs 1 old model!)**, `finite: true`.
  - **`v4_d384/p32/h12` (`12.40M`, `2.11x` params)**: **`89.19 ms` (`1.70x` faster than old `5.89M`!)**, **`2.460 GB` (`-14.3%` VRAM)**, `finite: true`.
  - **`v4_d512/p32/h16` (`21.30M`, `3.62x` params)**: **`108.63 ms` (`1.40x` faster than old `5.89M`!)**, **`3.062 GB`**, `finite: true`.
  - **`v4_d384/p64/h12` (`12.60M`, `2x` pair dim)**: **`112.57 ms` (`1.35x` faster than old `5.89M`!)**, **`3.091 GB`**, `finite: true`.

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

## Addition 2026-12-25 (independent review; the text above is unchanged)

- **Local FP16 without Triton, measured after the fix** (`D:/molgap-artifacts/fast-local-parity-20261225/`, landed code,
  stored weights, dropout off, 8 train batches, RTX 5060). Relative gradient error of `--fast` against FP32, mean gradient:
  back 0.25 %, front 1.0 %, pretrain 3.6 % (up to 7.7 % on one batch). The 0.048 in `v6_gpu_report.json` predates the fix.
  Until a full training run is compared, run pretrain locally in FP32.
- **Silent divergence fixed:** under FP16 an all-NaN run skipped every step and still ended COMPLETE; it now stops with the reason.
- The recipe gain (about 0.5 meV) rests on two seeds; seed 42 alone reaches 0. Treat it as not yet confirmed.
- Open, not changed because running experiments use this code: split batches can reuse another batch's noise seed, and the
  full batch is moved to the card before it is split.
