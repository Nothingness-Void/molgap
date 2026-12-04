# Full-Scale SSWL-x (10.86M Params, BF16 + B512 VRAM-Resident) on IMS

Preregistered before any 3.25M training. Pure 2D graph architecture (`d=256, p=48, L=8, FFN=2304`, 10,855,198 parameters, dual-axis bond-local pair updates). Target: PCQM4Mv2 B3LYP HOMO-LUMO gap (eV).
Candidate stage: adds only `experiments/pcqm_sswl_x_full_bf16_ims_20261204/`; zero edits to `src/molgap/`, `platforms/`, `docs/operations/`, or `tests/`.

## Question and Decision Gate

At 500K rows (`pcqm_sswl_scale_500k_20261203`), `sswl_x` (10.86M) improved over small SSWL by −5.753 meV (109.581 vs 115.335 meV) and showed strong data-limited overfitting (eval train MAE 80.904 meV, dev−train +28.678 meV) while maintaining lower pairwise residual correlation with DeMol (0.860) and GPT-T (0.863) than DeMol↔GPT-T (0.880).
This full-scale run tests one direct question:
**When freed from the 500K data bottleneck (3.25M training rows on IMS A100), does `sswl_x` become a competitive, decorrelated third full-scale architecture that materially lowers the 82.746 meV six-model `tail_holdout_v1` ensemble?**

## Data and Protected Roles

- Training rows: `[0, 3,250,000)` only (`source_idx < 3,250,000` asserted at shard load), reusing the already-verified IMS 65-shard graph cache (`/lustre/home/users/sm2/chou/molgap-v4-submit/runs/pcqm-demol-full-scale-ims-20261129-s42/output/cell_cache`) read-only and streamed into A100 VRAM.
- Target centering: mean `5.69484785548952` eV, std `1.1609073178422544` eV (exact full-scale DeMol r3 contract).
- `tail_holdout_v1` (rows `3,250,000..3,378,605`), official valid, and test are NEVER opened during training or selection. After pass 60 completes, the pass-60 primary EMA checkpoint is scored offline ONCE on `tail_holdout_v1` via `platforms/local/pcqm_tail_holdout_eval.py`.

## Training Contract (Matching Proven Full-Scale DeMol r3)

- Architecture: exact `sswl_x` (`d=256, p=48, L=8, FFN=2304`, `drop_path=0.10`), seed 42, strict parameter-count (`10,855,198`) and weight-load equivalence verified against archived `pcqm_sswl_scale_500k_20261203/models.py`.
- Precision & Optimization: FP32 master weights, optimizer, EMA, and loss; BF16 autocast forward/backward with TF32 enabled; physical batch `512` (`drop_last`), `60` passes (`380,820` steps), fused AdamW `lr=0.002` (`sqrt(4)` scaling), `weight_decay=0.05`, gradient clip `1.0`, 4-pass warmup + cosine decay to `1e-6`, primary EMA `0.996006` (`0.999^4`) and auxiliary EMA `0.9996` (`0.9999^4`) strictly inside `with torch.no_grad():`.
- IMS Resources: Queue `H`, 1 NVIDIA A100 (80 GB), 8 CPU cores, 4 OpenMP threads, 15 GB host cgroup memory ceiling (buffered shard read + page-cache eviction + per-pass RSS logging), atomic per-pass `last_checkpoint.pt` + clean exit `2` before segment walltime for seamless resume; hard total budget cap `<= 50` A100-hours.

## Preregistered Acceptance Gate (Offline Once on `tail_holdout_v1`)

Compare fixed pass-60 primary EMA predictions on `tail_holdout_v1` using 2,000 paired row bootstraps (`default_rng(42)`):
1. **Primary ensemble gate**: equal-weight 7th-seat addition (`(6 incumbent members + SSWL-x) / 7`) OR pre-declared 3-family equal blend (`(GPT-T s42 + DeMol s42 + SSWL-x s42) / 3` vs `(GPT-T s42 + DeMol s42) / 2` = `83.932 meV`):
   - **KEEP** iff 7-member equal-weight tail MAE improves over the 6-member incumbent (`82.746 meV`) by **>= 0.50 meV** with paired 95% CI upper bound `< 0` AND standalone `sswl_x` tail MAE `<= 88.50 meV`.
   - **STOP / NULL** otherwise (also record exact 3-family blend delta and residual correlations with DeMol and GPT-T).
2. **Pre-submission Gates**: local RTX 5060 BF16 smoke + kill/resume bit-exactness + flat RSS + VRAM/walltime projection (`<= 50` A100-hours), `v4_submit` dry-run validation, and Pi cold audit `VERDICT: PASS` before IMS submission.
