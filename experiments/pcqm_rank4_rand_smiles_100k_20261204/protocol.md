# Blueprint Rank #4: 16-Layer Randomized-SMILES Pure Sequence Transformer (100K Decorrelation Screen)

Preregistered before any 100K training. Pure 2D sequence only (zero graph message passing, zero 3D coordinates). Target: PCQM4Mv2 B3LYP HOMO-LUMO gap (eV).
Candidate stage: adds only `experiments/pcqm_rank4_rand_smiles_100k_20261204/`; zero edits to `src/molgap/`, `docs/operations/`, or `tests/`.

## Question and Decision Gate

Check C (2026-12-04) established that improving the 82.746 meV 6-model full-scale ensemble by >= 1.0–1.4 meV via a new member requires low signed-residual correlation (`rho <= 0.82–0.85` at competitive accuracy), whereas all tested 2D graph/cell encoders correlate at `0.86–0.90`.
This 100K screen tests one primary question:
**Does a 16-layer pure sequence Transformer trained on randomized isomeric SMILES achieve materially lower residual correlation (`rho <= 0.82`) with 2D graph/cell backbones while maintaining competitive 100K accuracy (`<= 155 meV`)?**

## Data, Tokenization, and Roles

- Train rows `[0, 100000)` and development rows `[500000, 550000)` from the pinned fixed PCQM4Mv2 dataset (zero touch on `tail_holdout_v1`, official valid, or test).
- Lossless SMILES lexical tokenizer preserving atom tokens (including bracketed atoms/charges/explicit H/chiral `@`/`@@`), bond tokens, branches, stereo `/`/`\`, and ring digits; zero truncation on train and 50K dev.
- Inference always evaluates **1 canonical isomeric SMILES per molecule** (single-view pure 2D).

## Architecture and 2x2 Factorial Dual-T4 Arms

- Model: 16-layer bidirectional Pre-RMSNorm Transformer, `d_model=384`, `n_heads=6`, SwiGLU FFN `1024`, dropout `0.10`, mean-pool (masked non-pad) scalar gap readout (exactly `28,351,489` params; fixed sinusoidal PE scaled by `0.02` to match the embedding init std `0.02`), independent random initialization (seed 42).
- Optimization: FP16 autocast with GradScaler on Tesla T4 (FP32 master weights, optimizer, EMA, loss), batch size `256` (length-bucketed padding), `60` passes, AdamW `wd=0.05`, peak LR tuned/fixed in `train_config.json` (4-pass warmup + cosine to `1e-6`), gradient clip `1.0`, EMA `0.999`, normalized gap L1 loss.
- **2x2 factorial balanced across 2 Tesla T4 GPUs (100% dual-T4 saturation)**:
  - T4 #0: `A_canon_rope` (100% canonical SMILES + RoPE) -> `D_canon_sin` (100% canonical SMILES + fixed sinusoidal PE)
  - T4 #1: `B_rand_rope` (20% canonical + 80% seeded per-pass randomized isomeric SMILES + RoPE) -> `C_rand_sin` (same 20/80 randomized SMILES + fixed sinusoidal PE)
- Randomized SMILES views are generated deterministically by `(seed, pass_index, source_idx)` with zero dev leakage and full resume reproducibility.

## Preregistered Gates (Pass-60 EMA on 50K Dev `[500000, 550000)`)

1. **Factorial contrasts** (2,000 paired row bootstraps, seed 42):
   - Augmentation effect: `B − A` (RoPE) and `C − D` (Sinusoidal).
   - Positional-encoding effect: `B − C` (Randomized) and `A − D` (Canonical).
2. **Primary decorrelation & promotion gate** (computed on winning arm vs saved 50K dev predictions of 100K/500K GPT-T and DeMol):
   - **ADVANCE_TO_500K** iff winning arm has **signed-residual Pearson `rho <= 0.82`** against BOTH GPT-T and DeMol on `[500000, 550000)` AND **pass-60 EMA dev MAE `<= 155.0 meV`** (paired 95% CI upper bound `< 155.0`).
   - **STOP** otherwise (specifically, if `rho > 0.85` OR dev MAE `> 165 meV`, close the pure-sequence direction permanently with zero 500K/full-scale spend).
3. **Budget & Mechanical Gates**: Kaggle 1 dual-T4 (`['Tesla T4', 'Tesla T4']` asserted), local RTX 5060 2-pass smoke + kill/resume verification, projected Kaggle wall `<= 6.0 h`, Pi cold audit `VERDICT: PASS` before submission.
