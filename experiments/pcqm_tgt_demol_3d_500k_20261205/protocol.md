# Two-Stage Pure Neural Distance Distribution (`M1_molmean`) -> 3D-Augmented `DeMolCIN` (`DeMol3D`, 500K Fast Falsification)

- **Experiment**: `pcqm_tgt_demol_3d_500k_20261205`
- **Trajectory**: `T-pcqm-tgt-demol-3d-500k-20261205`
- **Track**: Track B (PCQM4Mv2 B3LYP HOMO-LUMO gap, strict **100% pure-2D inference** — zero RDKit conformers, zero force fields, zero external data at inference).
- **Protected roles**: `tail_holdout_v1` (rows `3,250,000..3,378,605`), `official_valid`, `test_dev`, and `test_challenge` are NEVER opened or read.
- **Scope**: Adds ONLY `experiments/pcqm_tgt_demol_3d_500k_20261205/`; zero edits to `src/molgap/`, `platforms/`, `docs/operations/`, or `tests/`.

## Scientific Question & Reused Stage 1
- Reuses our accepted 500K pure-2D Stage 1 neural distance distribution predictor `M1_molmean` (`pcqm_tgt_neural_dist_500k_20261204`, `final_ema.pt` SHA-256 `cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f`, Kaggle dataset `kaseichou/molgap-tgt-stage3-molmean-ckpts-500k-v1`).
- Tests whether plugging frozen `M1_molmean` in front of a 3D-distance-augmented cellular complex backbone (`DeMol3D`, preserving `DeMolCIN`'s atom–bond–angle–ring–global inductive bias) beats pure-2D `DeMol` (`97.428 meV`), matches or beats 500K two-stage `M3_molmean_s015_sample` (`91.159 meV` `k8 m1-only` / `91.855 meV` `k8 m1+m2`), and adds true cross-family ensemble gain to decide whether 3.25M full-scale A100 training should run `3D-DeMol`, `3D-GPT-T`, or both.

## `DeMol3D` Architecture (Zero-Initialized 3D Hooks over `DeMolCIN`, FP32, LayerNorm-only)
Four modular extensions inside `experiments/pcqm_tgt_demol_3d_500k_20261205/demol3d.py` (all 3D input projections strictly zero-initialized at last layer so step-0 output equals `DeMolCIN` for any distance input `D`):
- **(a) Local 1-bond length**: 32-center Gaussian RBF (`[0, 8.5]` Å) of `D[g, u, v]` added via zero-init `Linear(32, d_b)` at bond init and each `CellBlock3D` entry.
- **(b) Local 2-bond (`1-3`) angle distance**: 32-center Gaussian RBF of `D[g, other_src, other_dst]` added via zero-init `Linear(32, d_b)` into `lg_gate` (pre-sigmoid) and `lg_msg`.
- **(c) Through-space non-bonded 3D distance-biased attention**: Inside each `CellBlock3D` (after atom–bond and line-graph updates, before ring/global updates), dense `(B, L, d_a)` 4-head SDPA (`d_head=36`) with 32-center RBF bias + soft cosine cutoff `w(d) = 0.5*(cos(pi*d/8.5)+1)` (`log(w.clamp_min(1e-6))`), keeping diagonal unmasked to prevent NaN on 1-atom molecules, zero-init output projection.
- **(d) Clean-distance 64-bin denoising auxiliary head**: On final normalized `h_a` (`cat(h_i+h_j, |h_i-h_j|)` -> `LN -> Linear(2*d_a, 128) -> GELU -> Linear(128, 64)`), trained with `molecule_mean_ce` (`lambda_denoise = 0.25` in Stage 2, `0.125` in Stage 3; calibrated before launch from `1.0` after local RTX 5060 `verify.py` measured step-0 `aux/main` grad ratios `0.586–1.002` and post-2-pass ratios `0.343–3.937` at `lambda = 1.0`; at `lambda = 0.25`, all 6 step-0 ratios land in `[0.147, 0.251]` inside `[0.1, 0.5]`, while 3/12 post-2-pass extreme-size batch readings project outside `[0.1, 0.5]`: `0.984`, `0.658`, `0.086`, accepted and recorded prior to launch).

## Dual-T4 Two-Stage Protocol (500K Train `[0, 500000)`, 50K Dev `[500000, 550000)`, Seed 42, FP32, Batch 256)
- **Stage 2 (Kaggle Dual-T4, 50 passes, resumable across sessions if T4 pass time > 600s; `sigma=0.15`, `nu=1.0`, row-L2-normalized noise)**:
  - **T4 #0 (`D3_full`)**: `(a)+(b)+(c)+(d)` (local + through-space 3D).
  - **T4 #1 (`D3_local`)**: `(a)+(b)+(d)` (local bond/angle 3D only, NO through-space `(c)` — directly isolates whether `DeMol` needs non-bonded through-space 3D attention!).
- **Stage 3 (Kaggle Dual-T4, 20 passes, frozen stochastic `M1_molmean`, `train_dist_mode=sample`, `lr=2.75e-4`, `warmup=0`, `lambda_denoise=0.125`)**:
  - Finetune both Stage 2 passing arms (if one fails Gate 2, run second seed `43` of the passing arm).
  - Pure-2D evaluation on 50K dev: `k1`, **`k8_sample_m1_only_dropout_mean` (preregistered primary headline)**, and `k8_sample_m1_m2_dropout_mean` (for cross-experiment comparability).
- **Confound disclosure**: Pure-2D `DeMol` reference (`97.428 meV`, pass-50 best EMA of 60-pass `B=128` schedule) used a different batch size/schedule than this `B=256` size-sorted engine; therefore the `−4.0 meV` standalone comparison against `97.428 meV` includes engine/schedule differences, while the 3.25M promotion gates against `M3_molmean_s015_sample` (`91.159 meV`) and OOF blends (`E1`, `E2`) are completely free of that confound.

## Preregistered Hard Gates (50K Dev `[500000, 550000)`)
1. **Gate 2 (Stage 2)**: Clean DFT dev MAE `<= 80.0 meV` AND `min(zero_distance_mae, shuffled_distance_mae) - clean_mae >= 5.0 meV`. Log zero-shot `M1_molmean -> DeMol3D` MAE and `D3_full - D3_local`.
2. **Gate 3 (Stage 3, primary = `k8_sample_m1_only_dropout_mean`)**:
   - **Standalone PASS**: `<= 93.43 meV` (`>= 4.0 meV` vs pure-2D `DeMol` `97.428 meV`, paired bootstrap 95% CI upper `< -3.0 meV`, `k8` distance spread `>= 0.15 Å`).
   - **STOP**: `> 95.93 meV`.
3. **3.25M Promotion Gate** (recomputing `ref3 = OOF([DeMol, GPT-T, M3_molmean_s015_sample(m1_only=91.159)])` in the same OOF code):
   - **Condition S**: `3D-DeMol <= 91.159 meV` (paired bootstrap 95% CI upper `< 0`).
   - **Condition E1**: `OOF([M3, 3D-DeMol]) <= OOF([M3]) - 1.5 meV`.
   - **Condition E2**: `OOF([DeMol, GPT-T, M3, 3D-DeMol]) <= ref3 - 1.0 meV`.
   - Promote `3D-DeMol` to 3.25M A100 iff **`S` OR (`E1` AND `E2`)**; select `D3_local` over `D3_full` if `|D3_full - D3_local| < 1.0 meV`.
