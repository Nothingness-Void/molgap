# DeMol-CIN fast-path qualification (local, 2026-11-29)

Written before any measurement. Local RTX 5060 (8 GB, display shared), torch 2.7.1+cu128 (the IMS torch), Windows, `training_workers=0`.
Question: which faster FP32 B128 training path for DeMol-CIN (DropPath 0.10, capped rings, compact CSR, cached context) can the IMS v4 route use by default?
No IMS or Kaggle submission, no shared v4 file edit, no tail/valid/test label read. Branch `codex/exp/demol-fast-path-qual-20261129` from `molgap-desktop` plus the DeMol module of `codex/exp/demol-droppath-fast-500k-20261127` (blob unchanged).

## Arms
- **S** slow reference: runner as v4 runs it today (`configure_fp32_determinism`, deterministic algorithms on, memory-fill context).
- **N** determinism off: same code, `torch.use_deterministic_algorithms(False)`, memory-fill context bypassed. Still FP32, TF32 off, B128.
- **G** whole-step CUDA graph on top of N: padded fixed-shape batch, forward + backward + clip + AdamW(capturable, tensor lr) + EMA in one graph; batches over the caps run eager.
- Combined arm only if each part passes alone.

## Data and roles
Train rows 0..99,999 of `pcqm_fixed_100k_v1` (same bytes as the first two shards of the 500K root). A final-only recipe (no development role, `final-ema`) is used, so the runner never reads a dev role.
Dev MAE is scored offline on rows 500,000..549,999 (shard 0010 of `pcqm_fixed_500k_v1`) only. Tail, official valid and test are not read.
Recipes are local copies of the 100K DropPath 0.10 recipe with `torch_version` 2.7.1 (a value the recipe schema already allows) and a short schedule: 3 passes (2,343 steps), warmup 1 pass, cosine to the end of pass 3. Recipe sha256 is recorded.

## Speed rule
- Metric: end-to-end mean step time through the real runner (`family_recipe_run.py`, `--training-workers 0`), steps 100..600, wall clock, no per-step sync. Each arm is run twice, interleaved (S N G S N G); the arm value is the median of its two runs.
- Qualified speed: arm step time <= baseline S / 1.5 (speedup >= 1.5x).
- Also reported: loader-only time per batch (workers=0), GPU max memory reserved (must stay < 6 GB), kernel-launch-free step estimate. Workers=0 puts CPU collation on the training thread; the IMS run uses a worker process, so the local end-to-end figure can understate the fast arms. Reported, not corrected.

## Equivalence rule
Facts from memory: cross-init spread at 100K is 1.63 meV (different initial weights and data order). A same-seed pair shares init, data order and DropPath stream design, so its spread is a different, unmeasured quantity (call it the same-seed self-noise floor, measured here by running a fast arm twice).
1. Step-wise (DropPath off, mode `demol_cin`, first 100 steps, same init, same batches): step 1 loss relative difference <= 1e-5; max relative loss difference over 100 steps <= 1e-3. The whole divergence curve is stored. Slow arm run twice must be bitwise equal (reference check).
2. Final dev MAE (DropPath 0.10 recipe, 3 passes, same seed, same data order, EMA 0.999 final weights, rows 500,000..549,999):
   - PASS iff |MAE(S) - MAE(F)| <= 0.5 meV AND the fast arm's own repeat |MAE(F) - MAE(F')| <= 0.5 meV.
   - If the repeat difference exceeds 0.5 meV the verdict is INCONCLUSIVE (the 0.5 rule cannot be read through that noise), never PASS from one pair.
   - Paired per-row difference with a 2,000-draw bootstrap 95% interval (seed 42) is reported.
3. Graph arm RNG caveat (stated up front): a captured graph draws DropPath numbers from the graph-registered CUDA generator stream, so DropPath-on runs cannot match eager step by step. For G only the DropPath-off step-wise check (1) and the statistical check (2) apply.

## Resume and early-exit rules
- Resume after kill: run the arm, hard-kill the process after step >= 300 (checkpoint every 128 steps), rerun the same command to step 600. Pass iff the checkpoint loads strictly, the sampler cursor/pass index and optimizer step continue from the last checkpoint step, and post-resume per-step losses stay within 1e-3 relative of an uninterrupted run of the same arm for the first 20 steps after resume (bitwise equality is not expected for non-deterministic arms; it is required for S).
- Early exit: report whether the shared serial/recipe runner has any step-time gate. A fast path needs a gate that stops the job when the median step time is slower than the declared limit; check with a forced limit that the exit code is the pause/stop code.

## Graph stop rule (timebox)
Order of fixes: loss masked to the 128 real rows, DropPath draws for real rows only, tensor learning rate, finite checks outside the graph, recapture after resume, eager fallback over the caps. If the DropPath-off step-wise check (1) still fails after these, stop and report the exact failing item.

## Not decided here
Whether v4 may run these arms. The report lists the switches and a proposed minimal diff; shared v4 files stay untouched.
