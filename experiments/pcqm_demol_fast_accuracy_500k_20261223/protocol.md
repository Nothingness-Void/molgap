# Accuracy of the fast training step for single DeMol-CIN at 500K (frozen 2026-12-23, before any result)

## Baseline (stored, not rerun)

`pcqm_demol_droppath_fast_500k_20261127`, both arms (Kaggle T4, FP32, torch 2.11.0, seed 42, batch 128, 60 passes,
AdamW 1e-3, WD 0.05). Per-row pass-60 EMA 0.999 dev predictions were computed offline on 2026-11-28
(`score.py` pins their sha256). MAE on rows [501000, 550000): `droppath010` 98.344848 meV, `no_droppath` 99.994392 meV.

## Arms (one dual-T4 kernel, both on the fast step)

- **droppath010** — decides. The baseline's recipe (`recipe.json`).
- **no_droppath** — report only. Same recipe with the model's DropPath rate set to 0; no random draws in the step.

## What the run keeps and what it changes

Kept: the registered trainer (`family_recipe_run`: model construction, sampler order, schedule, AdamW, clip, EMA 0.999
and 0.9999, eager dev evaluation, selection, checkpoint, resume).

Changed: GPU-resident padded collation (`pcqm_demol_speed_20261223/fastdemol.py`), the step captured as one CUDA graph,
`torch.compile` on the cell blocks, deterministic algorithms off.

`recipe.json` differs from the baseline `training_contract.json` in identity fields (the dataset manifest path, the
initial-state hash, which only names the state the model builds from the seed, and the train role digest in the form
`family_recipe_run` checks) and in one dropped report: the auxiliary 0.9999 EMA is not kept or evaluated. It never
touches the trained weights or the 0.999 EMA, decides nothing here, and its two-per-pass evaluations would have put the
kernel near the 4 h limit.

So "same seed" means same initial weights and batch order, not the same noise: DropPath draws 129 values per block
(one for the pad graph) instead of 128, AdamW is capturable, and the GPU sums are not deterministic.

## Rule (`score.py`)

Primary: `droppath010`, pass 60, EMA 0.999, rows [501000, 550000).

- **ACCURACY_PASS** if |fast - baseline| <= 0.5 meV; else **ACCURACY_FAIL** (the fast step is not adopted).
- **INCOMPLETE** without pass 60: resume, do not judge. A non-finite loss or a compile failure: INCONCLUSIVE.

Reported beside it, never deciding: the `no_droppath` delta, the 95 % row-block interval (blocks 500, 1000, 2000), the
best-EMA checkpoint, train seconds per full pass and evaluation seconds.

## Limits, stated before the run

- One run per arm. Seed-to-seed or run-to-run spread is not measured here and may be near 0.5 meV, so one pair can miss
  or meet the limit by chance.
- The baseline ran in November on two shared lanes; its pass time is not a clean speed reference. Speed is reported, and
  the speed study's eager T4 step (146.9 ms) is the nearest same-card comparison.

## Local checks before the push (RTX 5060, torch 2.7.1, smoke copy of the recipe)

- The trainer's eager evaluation of the stored `droppath010` best checkpoint: 97.428322 meV on 50K (stored 97.428322),
  largest per-row difference 1.9e-6 eV.
- DropPath off, 40 steps, eager trainer step (deterministic) against the fast step: largest loss difference 5.2e-6,
  mean weight difference 6e-8 against a mean weight move of 1.4e-3. 25.6 against 98.3 ms per step.
- DropPath on: four replays of one batch with lr 0 give four different losses (the captured draws change).
- Resume through `family_recipe_run`, pause at steps 3900 and 3950 across the pass boundary with dev evaluation. From the
  step-3950 checkpoint, model, EMA, AdamW moments, LR and RNG are restored exactly and 20 steps match eager within 2e-6.
- Pass 1 against the baseline's own trace (`droppath010`): train L1 0.2647 (normalized) stored, 0.2650 and 0.2661 fast;
  `no_droppath` stored 0.2402, so the captured DropPath behaves as 0.10 and not as off. Dev EMA 190.68 stored, 192.25
  and 194.33 fast.
- The two fast runs from seed 42 differ already in train MAE over pass 1 (311.9 and 313.2 meV; 3900 of the 3906 steps of
  the second ran before its pause). Non-deterministic early trajectories are not repeatable to 0.5 meV on dev; the
  pass-60 spread is unmeasured.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000, official valid or test is
read. Inference is pure 2D.
