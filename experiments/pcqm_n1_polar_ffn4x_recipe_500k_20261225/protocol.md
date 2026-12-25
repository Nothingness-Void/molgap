# N1 Protocol: Polar-H + 4x FFN + Linear/Decay Recipe (500K Back Stage)

- **Question**: Does stacking three previously uncombined back-stage improvements — explicit polar-H (`-1.37 meV` alone), 4x FFN width expansion (`10.61M` params), and the new back recipe (`-0.52 meV` with 4x FFN without polar-H) — beat the archived polar-H back baseline (`lambda_denoise=0.1`) by at least `1.0 meV` on 500K dev?
- **The one change**: Back-stage (`C1`) only, initialized from archived same-seed polar-H `M2_sigma015/final_ema.pt` with frozen `M1_molmean/final_ema.pt`:
  - Function-preserving 4x FFN expansion (`expand_ffn_width(..., ffn_mult=4.0, use_swiglu=False, seed=seed)` from `experiments/pcqm_speed_v2_20261224/width_expand_v5.py`), expanding `5.89M -> 10.61M` params with bit-exact step-0 output.
  - Recipe: `lr=3.0e-4`, `min_lr=1e-8`, `weight_decay=1e-3`, `lr_schedule="linear"`, `warmup=2`, `lambda_denoise=0.3`, `lambda_end=0.02`, `ema=0.999`, `passes=20`, `--fast` (Speed-v6 FP16 + Op1 Triton epilogue + `FrozenM1UltraFP16` + `w>=24` micro-batching).
  - Note: Original recipe warmed up for 6% of steps; `front_back` warms up by pass (`warmup=1` is no-op), so `warmup=2` passes is used.
- **Control**: No control arm trained (user decision 2026-12-25). Paired row-by-row against archived same-seed polar-H FP32 `lambda=0.1` predictions (`D:/molgap-artifacts/c1-polar-lambda-20261223/local/polar-s4{5,6}/C1_exrbf_frozen/dev_predictions.npz`; `s45=89.464 meV`, `s46=89.740 meV`, 4-seed mean `89.840 meV` K=1).
- **Decision line (2-seed mean paired delta, K=1 final EMA, 49,000 dev rows `[501000, 550000)`)**:
  - `<= -1.0 meV` and 95% paired bootstrap CI excludes `0`: advance to N6 full-scale candidate set.
  - `(-1.0, -0.4] meV`: signal only (note `--fast` FP16 carries `~+0.24 meV` measured non-polar offset; differences `< 0.5 meV` are `insufficient_evidence`).
  - `> -0.4 meV`: stop.
- **Seeds**: `45`, `46` (same-seed archived polar-H M1/M2 weights).
- **Data**: Official 500K train `[0, 500000)`, dev `[500000, 550000)` scored on `[501000, 550000)` (49,000 rows), polar-H overlay `polar_h_550k.pt`. Zero `tail_holdout_v1`, official valid, or test rows.
- **Budget & hardware**: Colab T4 (`high_mem=true`, fallback L4), `cu_cap = 5.5 CU` per seed (~1.0–1.2h T4 expected, ~2.5 CU/seed, <= 11 CU total).
