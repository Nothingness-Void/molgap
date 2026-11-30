# Fast engine 500K A/B on IMS A100: draft (revised 2026-11-25, not committed, not submitted)

Status: draft for the user and Opus. No training, no submission, no tail read has happened.

## 1. Question

Does the fast engine (non-deterministic kernels, AMP FP16, static 20-atom buckets, edge-count buckets
in steps of 256, shortest paths computed once and kept on the GPU, batches built on the GPU)
train the same GPT-T BondLocal + PairNorm recipe at 500K (a) faster and (b) to the same accuracy,
on the same A100 platform as the existing baseline?

## 2. Two conditions

| | Baseline (existing, not re-run) | Fast engine (one new job) |
|---|---|---|
| Run | `ctl-500k-s42`, IMS job 2146337, run `gptdftp1-chain-20261123` | new single-item IMS job |
| Model, recipe | GPT-T degree BondLocal + pair_update_norm, 5,871,201 params | same model |
| Init | `init/s44.pt` sha256 2415cdbf... (in `pcqm_gptrans_dft_distance_aux_20261121/init/`) | same file, unwrapped from `model_state` |
| Seed, data | 42; train rows 0..499,999; dev 500,000..549,999 | same |
| Schedule | 60 passes, 234,360 steps, batch 128, lr 1e-3, 4 warmup + cosine to 1e-6, wd 0.05, clip 1.0, EMA 0.999 | same |
| Target norm | mean 5.413434769952119, std 1.176728647311213 | same (the engine has the 100K values hard-coded; must be changed) |
| Engine | FP32, TF32 off, deterministic, foreach AdamW, CPU loader | AMP FP16, non-deterministic, fused AdamW, GPU-resident batches, compile if available |
| Hardware | NVIDIA A100-SXM4-80GB, torch 2.7.1+cu126 | same runtime id `ims-a100-torch271-v1` |

## 3. Metrics

Accuracy, primary: selected-EMA MAE on `tail_holdout_v1` (last 128,606 train rows, never trained on).
Score each selected checkpoint once with `platforms/local/pcqm_tail_holdout_eval.py`. The job must save
the selected EMA weights in the family key layout (inverse of `load_from_gptrans_checkpoint`), so the
existing scorer and the baseline runs are scored by the same code. Official valid and test are not read.

Accuracy, secondary: dev MAE (rows 500,000..549,999) at the selected pass, evaluated every pass
(`eval_every=1`; the engine default is 2). The baseline `ctl-500k-s42` has dev 100.713 meV, so the
same-init, same-seed dev gap is available at once. Dev picked the pass, so it is a selection role.

Speed: seconds per pass from `train_log.jsonl` (`elapsed_s` differences), passes 3..60.

## 4. Reference numbers (all from records; none are mine)

Tail MAE, same 500K GPT-T PairNorm recipe, FP32 deterministic, `D:/molgap-artifacts/tail_holdout_master_leaderboard.json`:

| Run | Tail MAE (meV) |
|---|---:|
| init noise s43 / s44 / s45 / s46 (Kaggle, T4) | 108.357 / 107.273 / 108.091 / 108.037 |
| e2_ref s47 / s48 (Kaggle) | 107.849 / 107.642 |
| real-tri pair_update_norm s42 (arm of 11-18 test) | 107.779 |

Seven values: range 1.084 meV, mean 107.86. The four init-noise values: range 1.084, sample SD 0.47.
The pre-registered 500K init noise is on dev: range 1.332 meV, sample SD 0.520 meV
(`experiments/pcqm_gptrans_pairnorm_init_noise_500k/decision.md`; RML copy under `research_memory/derived/`).
`ctl-500k-s42` itself has no tail score yet (the P1 decision says tail scoring was not triggered).
Its `selected_model.pt` is retrieved on D:. Scoring it gives a same-init, same-seed tail baseline.
That is one more tail read of a new checkpoint and needs a decision.

Speed baseline, `ctl-500k-s42` (A100-SXM4-80GB, batch 128, FP32, 60 passes; `retrieved_job1/ctl-500k-s42/train_log.jsonl`,
`serial_summary.json`): wall 28,093.6 s; pass 1 539 s; passes 3..60 mean 466.6 s; median step 0.1196 s;
peak host RSS 4.95 GB. The `p1-500k-s42` arm of the same job: 484.6 s per pass (it adds DFT inputs, so it is not a baseline).
Other platforms (context only): local RTX 5060 84.55 ms/step = about 330 s/pass; Kaggle T4 profile 537.5 s/pass.
Note the A100 is slower per step than the 5060 here: the step is host-bound, which is what the fast engine removes.

## 5. Reading the result (no fixed gate)

- Accuracy: compare the fast tail MAE with the seven references above and with the 1.33 meV range and
  0.52 meV SD. A fast value inside the reference range is "no detectable change". A value outside the range is
  a flag, not a verdict, because there is one run. Same-init dev gap versus `ctl-500k-s42` is the second view.
- Speed: report ratio = baseline s/pass (466.6) / fast s/pass, and total wall including setup and evaluation.
- One run cannot split "non-deterministic noise" from "AMP precision". Both are inside any gap. A second
  condition (FP32, non-deterministic, buckets and GPU-resident data kept, AMP off) would split them. It costs
  a second job of about the same size (about 1.5x to 2x the first run's wall, an estimate). Recommend: do not
  add it now; add it only if the fast tail value lands outside the reference range.

## 6. Comparability, A100 baseline versus new job

Same: GPU model and runtime, model, init file, seed, data rows, steps, batch 128, lr, schedule, EMA, clip.
Different (each can move the numbers):
1. Precision: FP16 autocast with a GradScaler (skipped steps possible; log `scaler_skips`) versus FP32 with TF32 off.
2. Determinism: kernels non-deterministic, so two runs of the new job also differ.
3. Batch order: the engine draws `randperm(seed + epoch)`; the baseline uses its own `torch-pass-randperm` stream. Same sampler type, different order.
4. Padding: static 20 atoms and edge buckets. Parity was measured at 5e-7 in FP32 on the 100K init, so this is small.
5. Optimizer: fused AdamW versus foreach AdamW (same math, different rounding).
6. Compile: used only where Triton exists. Local Windows falls back to eager. A100 may differ.
7. Evaluation: the engine evaluates in AMP; the baseline in FP32. The tail scorer uses FP32 for both.
8. Wall includes different overhead: baseline wall counts a CPU loader and its checkpoint writes; the new wall counts GPU store building (about 1 to 2 min, estimate) and compile warm-up.
9. Queue and node: different node and time; A100 clock and CPU contention can move s/pass by a few percent.

## 7. Batch size (do not mix with the accuracy claim)

Changing batch size changes the recipe (lr rule, steps, noise), so it is not comparable to the baseline.
Options:
- A. Main job only at batch 128. Clean, but no speed ceiling.
- B. Main job at batch 128, plus a speed probe at the end of the same job: 200 steps each at batch 128, 256, 512,
  throwaway init, no accuracy output, runs only after the main item (it is skipped for time if the wall is short).
  Cost: a few minutes; one extra small recipe item. Gives samples/s on A100. Does not enter the accuracy result.
- C. Probe locally on the 5060. Cheap but the 5060 is not an A100, and its speed ranking differs (host bound versus device bound).
- D. Run batch 256/512 as full passes. Costs A100 hours and the accuracy is not comparable. Not now.
Recommend B. Memory is not the limit: the 500K store is about 0.45 GB on the GPU (see section 8).

## 8. Feasibility facts

- 500K train store on GPU: atoms 6.96M x (x 9 int16 + degree) about 140 MB; directed edges 14.47M x 10 bytes about 145 MB;
  uint8 shortest paths 99.9M entries about 100 MB; pointers and targets about 30 MB. Total about 0.42 GB train, 0.05 GB dev.
  Measured from the stored topology shards (ranges 0..499,999 and dev 500,000..549,999). The local 8 GB card is enough.
- Local data: the 500K manifest on D: has no geometry shards, but `pcqm_full_train_v1/store/topology/train` has the same graphs
  (x, edge_index, edge_attr, y, source_idx). The engine's loader reads a geometry-shard manifest, so a topology-shard path is needed locally.
- The engine loads `gptrans.pt`; the family init has `model_state` and `state_sha256` wrappers and is refused as is. Unwrapped, it loads cleanly (tested).

## 9. Minimal steps before any IMS submission

1. Open a clean worktree from the fast-engine branch (or the parent branch). Do not touch the main working tree.
2. Publish a prospective `trajectory.json` for this question (AGENTS.md: before any new training). Use existing RML tooling.
3. Get Opus review of the plan (project rule), including the open decisions in section 10.
4. Wire the engine into the IMS chain without hand-written glue:
   a. Constants: target mean/std and init file from the recipe, not the 100K module constants; `eval_every=1`.
   b. Add a fast-engine driver beside `family_recipe_run.py` (same stage outputs: `train_log.jsonl`, `selected_model.pt`,
      `last_checkpoint.pt`, `completion_manifest.json`, `run_provenance.json`, wall pause with exit 2 and `--resume`).
      The engine today has no checkpoint or resume code. Add them.
   c. Selected weights saved in the family key layout (inverse of the NHWC permutation) for the standard tail scorer.
   d. Register a new execution policy name. The V4 launcher refuses non-FP32 and TF32, and `family_recipe_run.py` writes `"precision": "fp32"` into provenance.
      The contract check must accept a named "amp-fp16-nondeterministic" policy. This is an adapter change: review it.
   e. Optional probe item (section 7, option B).
5. Build the recipe and a serial spec (one or two items), then run `platforms/ims/family_serial_rehearsal.py spec --repo <worktree> --run-spec <spec> --fixed-root <local root> --work <scratch> --max-steps 20`,
   which already covers the spec check, real steps, and the kill-and-resume chain. Local Windows: `training_workers=0`; no DeMol-CIN.
6. Read `platforms/REMOTE_HANDOFF.md` and the README sections "Standalone family models and resume" and "Serial chain"; check the maintenance window guard.
7. Submit with `.venv\Scripts\python.exe platforms\ims\v4_submit\submit_from_windows.py --spec <run_spec.json>` (clean, committed worktree). Retrieve with `--retrieve-to`.
8. After retrieval: tail-score the selected checkpoint once; close through the shared RML closure.

## 10. Cost estimate (mine, not a record)

Fast s/pass on A100 is unmeasured. The Kaggle Wave-1 T4 speed matrix has not been retrieved. Prior: the 11-15 local 5060 study,
different engine, batch 512: 167.9 s (TF32 baseline) to 122.8 s (FP16) per pass, about 1.36x. The step here is host bound
(A100 0.120 s versus 5060 0.085 s), so removing the host path may give more. Planning range: 2x to 4x, i.e. 115 to 235 s/pass,
2 to 4 h of training, plus 0.2 h setup and evaluation: about 2.5 to 4.5 h wall (baseline: 7.8 h).
IMS points (1 point per core-hour + 60 per GPU-hour): 1 GPU, 16 cores = 76 points/h, so about 190 to 340 points
(baseline ctl: about 593). Request a 12 h wall for safety; the job pauses itself and can resume.

## 11. Decisions needed

- Contract change to allow AMP FP16 and non-determinism in V4 (step 4d).
- Whether to tail-score `ctl-500k-s42` (paired baseline) now.
- Probe option (section 7), recommended B.
- Whether to add the FP32 non-deterministic second condition (recommended: not now).
- Whether to retrieve Kaggle Wave-1 first (read-only `retrieve_family_outputs.py --status`, not run here) to replace the speed prior with T4 numbers.
