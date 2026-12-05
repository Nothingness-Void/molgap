# Full-Scale 3.25M Stage 1 Pure-2D Distance Predictor with Hydrogen Auxiliary Regularization (IMS A100)

- **Experiment**: `pcqm_tgt_m1_full_hreg_ims_20261205`
- **Trajectory**: `T-pcqm-tgt-m1-full-hreg-ims-20261205`
- **Track**: Track B (PCQM4Mv2 B3LYP HOMO-LUMO gap, strict **100% pure-2D inference**).
- **Goal**: Train ONE universal 3.25M pure-2D Stage 1 64-bin heavy-atom distance distribution predictor (`M1`, 5.87M `GPTrans-T PairNorm`, LayerNorm-only) on all 3,250,000 non-tail training rows `[0, 3,250,000)` using our validated heavy-anchored hydrogen auxiliary regularization (`T1–T4`, stripped at export -> zero inference overhead), so the exact exported `final_ema.pt` (`TGTNet("m1")` interface) can feed BOTH 3.25M `3D-DeMol` and 3.25M `3D-GPT-T` downstream.

## Prior Evidence
- 500K two-stage pure-2D TGT (`pcqm_tgt_neural_dist_500k_20261204`, closed `KEEP`): `M1_molmean -> M2_sigma015 -> M3_sample` reached `91.855 meV` (`k8` headline) / `91.159 meV` (`k8 m1-only`), beating 500K `GPTrans-T` (`101.972 meV`) by `−10.12 / −10.81 meV` and 500K `DeMol` (`97.428 meV`) by `−5.57 / −6.27 meV`.
- 100K end-to-end Stage 3 hydrogen ablation (`D:\molgap-artifacts\tgt-m2-h-feed-100k-20261205\run_100k\summary.json`): training `M1` with heavy-anchored hydrogen auxiliary heads (`T1 dH`, `T2 dHH`, `T3 H-bond`, `T4 pyramidalization`) and stripping them at export (`H1` vs `H0`) cut Stage 3 `K=8 m1-only` dev MAE by **`−1.250 meV` (`95% CI [−1.612, −0.892] meV`)** with zero inference overhead, concentrating on hard molecules (`tertiary_amine −5.34 meV`, `hard10 −4.93 meV`, `non_aromatic −2.97 meV`). Feeding predicted H directly into `M2` (`H2` vs `H1`, `−0.24 meV`) failed the noise gate (`0.50 meV`) and is NOT carried to 3.25M.

## Data & Protected-Role Boundaries
- **Training rows**: `[0, 3,250,000)` (65 shards of 50,000 rows), reusing accepted IMS topology store (`/lustre/home/users/sm2/chou/molgap-gptrans-p1-full-20261201/data/ogb-train-full/manifest.json`), accepted heavy-atom DFT 3D sidecar (`/lustre/home/users/sm2/chou/molgap-gptrans-p1-full-20261201/sidecar/manifest.json`), and official SDF archive (`/lustre/home/users/sm2/chou/molgap-gptrans-p1-full-20261201/pcqm4m-v2-train.sdf.tar.gz`, SHA-256 `8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c`).
- **Protected roles**: `tail_holdout_v1` (rows `3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` are **NEVER opened, parsed, read, or scored** in either the CPU H-sidecar job or the A100 Stage 1 training job.
- **Generalization check**: True out-of-sample validation happens via downstream 3.25M Stage 2/3 gap models scored once offline on `tail_holdout_v1`. This Stage 1 job reports only training-pass loss trajectories and an explicitly labeled fixed-seed 50K **in-sample** sanity check (`mae_ge4`, `ce_pair`, `k8_spread`) to verify non-collapse.

## Architecture, Loss & IMS A100 Training Contract
- **Backbone**: `GPTrans-T PairNorm` (5.87M, LayerNorm only, zero BatchNorm), `TGTNet("m1")` 64-bin heavy-atom distance head + 4 training-only heavy-anchored hydrogen heads (`T1` 32-bin directed `dH`, `T2` 32-bin symmetric `dHH`, `T3` directed intramolecular H-bond logit with `pos_weight=10`, `T4` trivalent pyramidalization height).
- **Loss**: `molecule_mean_ce(heavy 64-bin)` + `1.0 * (0.3*T1 + 0.3*T2 + 0.1*T3 + 0.1*T4)`, strictly masked to `valid == True` rows.
- **Schedule (1× IMS NVIDIA A100-SXM4-80GB, 8 cores, `walltime=16:00:00`)**:
  - `batch_size = 1024`, `passes = 60` (`~190,380` steps), FP32 + TF32 (`configure_a100_fast_mode`), AdamW (`lr = 2e-3`, `weight_decay = 0.05`, `clip = 1.0`), 2-pass linear warmup -> cosine decay to `1e-6`, `dropout = 0.10`, `drop_path = 0.10`, EMA `decay = 0.996` (`BoundForeachEMA`, matching 500K B256 `0.999` sample window), `seed = 42`.
- **Two-stage IMS PBS execution** (strictly under `/lustre/home/users/sm2/chou/molgap-tgt-m1-full-hreg-20261205`):
  1. `h_sidecar.pbs` (`ncpus=8`, `walltime=02:00:00`, expected ~12 min): builds 65 atomic 50K H-sidecar shards `[0, 3,250,000)` + `h_manifest.json` (`max_heavy_coord_discrepancy_A <= 1e-3`).
  2. `train_m1.pbs` (`ncpus=8, ngpus=1`, `walltime=16:00:00`, `-W depend=afterok:<h_job_id>`, expected ~10–12h): runs `train_m1_full_ims.py --wall-seconds 55800`, atomic per-pass `last_checkpoint.pt` resume, exports stripped `final_ema.pt` / `selected_model.pt` verified `strict=True` into `TGTNet("m1")`, plus `final_ema_with_h.pt`.
- **Fail-closed gates**: abort on non-finite loss/grad, host RSS > 10 GB, VRAM > 35 GB, or strict load failure on stripped `final_ema.pt`.
