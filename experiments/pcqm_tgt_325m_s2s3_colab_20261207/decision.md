# Decision (2026-12-19): INCONCLUSIVE, registered after the run

Full-scale (3.25M rows) two-stage run, Colab (stage 2 on L4, stage 3 on A100), seed 42, finished 2026-12-07. This record was written on
2026-12-19, after the tail holdout had already been scored once. **No rule was frozen before that scoring**, so the
record carries no pass or fail verdict. It cannot be used to pick between models or to scale up.

Mechanical: all stages COMPLETE, so the protocol question (does the recipe train at 3.25M rows on Colab) is answered yes. Science: INCONCLUSIVE.

## What ran
- Stage 2: M2 pretraining on noisy DFT distances, 50 passes, sigma 0.15. Stage 3: M3 and C1, 20 passes each, lr 5.5e-4, batch 1024.
- Training rows [0, 3,250,000) of the minus-tail store, pure 2D at inference, same frozen full-scale M1 front.
- Evidence: `D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/` (`completion_manifest.json` COMPLETE for all stages; store sha256 `d091751905a6…9219`).
- Code: this directory (`train_325m_tgt.py`, `packed_store.py`, `eval_tail_holdout_tgt.py`, `train_config.json`).

## Tail holdout v1, scored once on 2026-12-07 (128,606 rows, MAE in meV, final EMA)
| Model | K=1 | K=8 | K=32 |
|---|---|---|---|
| C1 (Expected-RBF back) | 81.356 | 81.249 | not run |
| M3 (sampled distances) | 84.934 | 83.052 | 83.004 |

All five readings are listed as scored. Nothing was chosen between C1 and M3 or between values of K, and no
ensemble weight was fit on the tail.

## Allowed reading
Both models are single full-scale checkpoints trained on the same rows as the tail leaderboard's top row
(`gptrans_minus_tail_ens4_mc32`, 83.784 meV, a four-member ensemble) and as full-scale DeMol (85.944 meV,
decision `pcqm_demol_full_scale_bf16_ims_20261130`; that row is not on the board). C1 K=1/K=8 are 2.43/2.54 meV below the ensemble and 4.59/4.69 meV below DeMol. M3 K=8/K=32 are 0.73/0.78 meV below the ensemble and 2.89/2.94 meV below DeMol; M3 K=1 is 1.15 meV above the ensemble and 1.01 meV below DeMol. All gaps compare one seed-42 checkpoint with a four-member ensemble or a different model, so they are descriptive only, not a test.

## Limits (do not read past these)
- One seed. The backbone init is fixed, so there is no variance estimate. The only noise reference is the K1 100K init spread (1.63 meV), a different scale and architecture: background, not a gate.
- No prospective gate, no matched control, no ablation. The tail was read before this record existed.
- The 500K results of the same recipe (M3 91.855, C1 91.676 on dev rows) are a different contract. No 500K-to-full transfer claim is made, and dev-row numbers of the full-scale M1 are in-sample (dev rows lie inside its training rows), so none are used.
- Official validation and test are untouched. The tail is spent for these checkpoints; a second scoring is not allowed.

## Consequence
No recommendation changes. A claim that the two-stage line beats the current best at full scale needs a new
pre-registered contract with a second seed or an independent member and a fresh evaluation route that does not reuse
the tail for selection. That needs the user's approval for Colab hours.
