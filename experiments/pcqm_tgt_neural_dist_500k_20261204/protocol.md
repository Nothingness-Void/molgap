# Two-Stage Pure Neural Distance Distribution -> Noisy-3D Pretrained Gap Predictor (500K Fast Falsification)

Preregistered before any 500K training. **100% pure-2D inference** (zero RDKit conformers, zero force fields, zero external data at inference). Training uses PCQM4Mv2 official training DFT heavy-atom 3D coordinates (`[0, 500000)` train, `[500000, 550000)` dev).
Protected roles: `tail_holdout_v1` (rows `3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` are NEVER opened or read.
Candidate stage: adds only `experiments/pcqm_tgt_neural_dist_500k_20261204/`; zero edits to `src/molgap/`, `platforms/`, `docs/operations/`, or `tests/`.

## Backbone & Verified Local Data

- Backbone: `GPTrans-T PairNorm` (5.87M params, `node_channels=256`, `pair_channels=32`, `num_layers=12`, `num_heads=8`, LayerNorm only, zero `BatchNorm`), reusing `blocks[0]` pre-hook pair injection and `blocks[-1]` symmetrized `final_pair` extraction (`0.5 * (p_ij + p_ji)` on `[1:, 1:]`).
- 500K fixed 2D graph topology: `D:\molgap-artifacts\stage1b-matched-500k-20261202\fixed` (exact manifest copy of `D:\molgap-data\pcqm_fixed_500k_v1\manifest.json`; Kaggle 2 read-only mount `kaseichou/pcqm4mv2-ogb-fixed-500k-scnet-v1`, manifest SHA-256 `630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`).
- DFT heavy-atom 3D sidecars (`molgap-pcqm-dft-geometry-shard-v1`):
  - Train `[0, 500000)`: `D:\molgap-artifacts\dft_sidecar_500k_v3_20261121\shard_0000.pt .. shard_0009.pt` (92 MB).
  - Dev `[500000, 550000)`: `D:\molgap-artifacts\dft_dev_sidecar_500k_550k_20261123\shard_0010.pt` (9.6 MB).
  - Full row-wise `source_idx` & `atom_offsets` alignment asserted at load; all 3D-supervised losses (Stage 1 CE, Stage 2 gap L1 + denoising CE) are masked strictly to `valid == True` rows (train has 499,999 valid + 1 invalid row; dev has 50,000 valid rows).

## Three-Stage Architecture

### Stage 1: Pure-2D 64-Bin Distance Distribution Predictor (`M1`)
- Input: pure-2D molecular graph (standard OGB atom/bond features + shortest-path distance), zero 3D input.
- Head on symmetrized `blocks[-1]` `final_pair`: `LayerNorm(32) -> Linear(32, 128) -> GELU -> Linear(128, 64)`.
- Distance bins (0–8 Å, 64 classes): 63 uniform bins covering `[0.0, 8.0)` Å (`delta = 8.0 / 63`, centers `(k + 0.5) * delta`), class `63` overflow `d >= 8.0` Å.
- Loss on upper-triangle valid heavy-atom pairs `i < j` (`valid == True`): 64-class cross-entropy (per-molecule mean averaged across valid molecules in batch).
- **Stage 1 Dual-T4 Execution on Kaggle 2 (`kaseichou`)** (100% dual-T4 saturation via governed `push_kernel_with_accelerator.py --accelerator NvidiaTeslaT4` which provisions `['Tesla T4', 'Tesla T4']` on Kaggle at 1.0 GPU-h/wall-h; FP32 because stock `src/molgap` `index_add_` requires FP32; seed 42, 60 passes, AdamW + 4-pass warmup + cosine to `1e-6`, `dropout=0.10`, `drop_path=0.10`, EMA `decay_t = min(0.999, (1 + step)/(10 + step))` inside `torch.no_grad()`):
  - **T4 #0 (`M1_molmean`)**: Primary handoff default — hard one-hot 64-bin CE (per-molecule mean).
  - **T4 #1 (`M1_softbin`)**: Secondary ordinal-target ablation — 1-bin Gaussian-smoothed soft-label 64-bin CE (`sigma = delta = 8.0 / 63` Å over bins `0..62` for `d < 8.0` Å; one-hot bin `63` for overflow `d >= 8.0` Å; per-molecule mean). Replaces `M1_pairmean` before launch because Pi cold audit proved size-sorted batches make `molmean` vs `pairmean` differ by only 0.36%.
  - Both arms log both live and EMA 50K dev metrics (CE, overall MAE, `>= 4`-bond MAE, and bin-63 overflow rate).

### Stage 2: Noisy-3D Pretrained Gap + Clean-Distance Denoising Predictor (`M2`)
- Locally-smoothed 3D noise injection (TGT §3.2 Eq. 7, audited on 1,000 PCQM4Mv2 heavy-atom graphs up to max size 20 atoms — zero explosion; locked default: row-L2-normalized `w_ij = exp(-||r_i - r_j|| / nu) / sqrt(sum_k w_ik^2)`, `nu = 1.0` Å, `sigma = 0.20` Å, re-tunable only inside `[0.10, 0.20]` Å after Gate 1).
- Distance encoding: clipped `[0, 8.5]` Å -> 64-center Gaussian RBF -> 2-layer zero-init-last MLP injected into `M2.blocks[0]` pair channel (CLS row/col 0 and padding pairs strictly zero-masked).
- Dual-task loss (masked to `valid == True` rows): normalized gap L1 + `lambda_denoise * clean_64bin_CE`, with `lambda_denoise = 1.0` (updated before launch after Pi measured `aux/main` grad ratio = `0.035` at `lambda = 0.2` vs `0.176` at `lambda = 1.0`, inside the target `[0.1, 0.5]` band; verified in 100-step local smoke).
- **Stage 2 Dual-T4 Execution on Kaggle 1 (`nothingnessvoid`)** (zero weight dependency on `M1`; overlapped on Kaggle 1's expiring 12.54 h quota resetting 2026-12-05 09:00 JST ONLY after Stage 1 on Kaggle 2 passes live early-epoch `>= 4`-bond reduction check; formal pass-60 Gate 1 AND Gate 2 BOTH remain mandatory prerequisites before Stage 3; 50 passes, FP32, seed 42, `['Tesla T4', 'Tesla T4']` asserted):
  - **T4 #0 (`M2_sigma020`)**: Primary locked default (`sigma = 0.20` Å, row-L2-normalized, `nu = 1.0` Å, `lambda_denoise = 1.0`).
  - **T4 #1 (`M2_sigma015`)**: Preregistered sensitivity arm inside `[0.10, 0.20]` Å (`sigma = 0.15` Å, row-L2-normalized, `nu = 1.0` Å, `lambda_denoise = 1.0`), directly matched if Stage 1 `M1` reaches tighter long-range accuracy.

### Stage 3: Frozen-Stochastic `M1` -> `M2` Finetuning + Parallel Stochastic Pure-2D Inference
- Freeze all `M1` weights (weight SHA-256 invariance verified), enable `M1` Dropout under `torch.no_grad()`, sample mode distances `c_{argmax(logits)}` (overflow bin = `8.2` Å) online per training step into `M2` via the same 64-center RBF.
- Finetune `M2` for 20–30 passes (`gap L1 + lambda_denoise * clean_dist_CE`, `lambda_denoise = 0.5`, peak LR `0.25x–0.3x` Stage 2, cosine to `1e-6`).
- Pure-2D inference evaluation (desktop post-retrieval):
  - `K=1` deterministic (`M1.eval()`, `M2.eval()`, `argmax` decode).
  - `K=8` headline (`k8_sample_m1_m2_dropout_mean`): `Categorical(logits).sample()` (upper-triangle sampled & mirrored symmetrically) with `M1` & `M2` Dropout enabled, gated on `draw_spread >= 0.15` Å so conformer/distance uncertainty is genuinely marginalized.
  - Also report `K=8` median, `M1`-only Dropout (`sample` mode), `k8_argmax_m1_m2_dropout_mean` ablation, and end-to-end latency (`ms/mol`).

## Three Serial Preregistered Hard Gates (50K Dev `[500000, 550000)`)

1. **Gate 1 (Stage 1 `M1` — must pass before Stage 2)**:
   - On 50K dev true DFT distances (`d < 8.0` Å, `i < j`): beat shortest-path topological lookup baseline on overall MAE & CE, AND reduce **long-range non-bonded (`topological_dist >= 4` bonds) MAE by >= 20%** vs topological lookup (also log bin-63 overflow rate).
   - Post-retrieval desktop sub-report (`eval_gates.py --gate1-local`, ~3 min CPU): 2.4–3.5 Å intramolecular contact recall/AUC vs 5K unoptimized RDKit ETKDG sample.
   - **STOP** if `>= 4`-bond non-bonded MAE gain `< 15%`.
2. **Gate 2 (Stage 2 `M2` — must pass before Stage 3)**:
   - Clean true DFT 3D distance dev MAE **<= 85.0 meV** (plus log zero-shot `M1 -> M2` MAE).
   - **3D-channel usage control (preregistered)**: `zero_distance_mae_meV` and `shuffled_distance_mae_meV` must exceed clean DFT 3D MAE by **>= 5.0 meV**, proving `M2` actively uses the 3D distance channel rather than ignoring the zero-initialized RBF hook.
3. **Gate 3 (Stage 3 End-to-End Pure-2D Inference — desktop post-retrieval, decides 3.25M promotion)**:
   - Reference 500K baselines: `GPTrans-T` 101.97 meV, `DeMol` 97.43 meV, `DeMol + GPTrans-T` OOF blend 95.62 meV, `Stage 1B` 100.27 meV.
   - **PASS**: `K=8` (`k8_sample_m1_m2_dropout_mean`) pure-2D dev MAE **<= 97.97 meV** (`>= 4.0 meV` gain over `GPTrans-T`, 10,000-draw paired bootstrap 95% CI upper bound `< -3.0 meV`).
   - Also report: `K=8` vs `K=1` gain, signed residual correlations with 500K `GPTrans-T` and `DeMol`, 5-fold OOF 3-model blend delta vs `95.62 meV`, hard slices (`non-aromatic`, `COOH`, `tertiary amine`, `ring >= 7`, `hard10` = top 10% GPTrans-T 50K dev |error|), and latency (`ms/mol`).
   - **STOP**: end-to-end pure-2D MAE `> 99.5 meV` (`< 2.5 meV` gain).
