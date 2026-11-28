# GPT-T 20 layers, 200 passes at 3.25M rows (written 2026-11-27, before any result)

No result is claimed here. This file opens no protected role: official valid and test labels are not read.
Controls and recipe live in [the levers protocol](../pcqm_gptrans_full_levers_20261115/protocol.md),
[its C/D verdict](../pcqm_gptrans_full_levers_20261115/decision_CD.md) and
[the frozen recipe](../pcqm_full_minus_tail_fusion_20261113/recipe_frozen_gptrans.md).

## Question
Does 200 passes beat 60 passes for the strongest single GPT-T model at 3.25M rows?

## Controls (tail_holdout_v1 MAE, from decision_CD.md; not re-scored)
- Lever C, 20 layers, 60 passes, same init and recipe: 87.048 meV. This is the main control.
- Arm D, 12 layers, 90 passes: 87.130 meV.
- Spread of four 12-layer B1024 inits: sigma 0.099 meV (decision_CD.md). The 1.5 meV bar below is the levers rule
  max(1.5, 3 sigma). It is one run against one run, so it is a bar, not a proof.

## Recipe: lever C with one change (passes 60 -> 200)
Same as lever C: 20 layers (9,529,761 parameters), width 256, batch 1024, lr x 2.8284271, EMA decay 0.99202794,
seed 42, TF32, no compile, rows [0, 3,250,000) (first 65 shards, `--max-shards 65`), 4 warmup passes.
Init `gptrans_init_l20_s42.pt`, file sha `8ee2d6aa...`, state sha `15aa22a9...`.
Runner `platforms/colab/pcqm_k1_b1024_production/train_full_b1024.py`, sha `120d5571...`, unchanged.
The launcher sets `TOTAL_EPOCHS = 200`: 3,173 steps per pass, 634,600 steps; cosine falls to 1e-6 at pass 200.
A CPU check of the pinned runner's recipe builder gives 190,380 steps at 60 passes, 285,570 at 90 (the number arm D logged
on IMS) and 634,600 at 200, each with warmup 4 passes.
Run directory `gptrans-b1024-l20-200ep-s42-20261127`. It is new on purpose: the resume check does not compare the pass
count, so this run must never resume a 60-pass directory.

## Data identity
The job reads the same bytes lever C read: the 65-shard store of the s42 root, manifest sha `7d358a67...`, through
symlinks. The links are not read-only: the target store is writable, so nothing here stops a write through them. It does not read the fixed root (`pcqm4mv2-fixed-v1`, registry manifest `3068631c...`, 68 shards).
The launcher pins `7d358a67...` and fails if any shard from 0065 on exists under its `data/`.

## Segments
One job cannot finish 200 passes: lever C ran 13.82 A100 h per 60 passes (829 s per pass), so 200 passes need about 46 h.
Each job runs 24 h and pauses itself 1,800 s before the end (training budget 84,600 s) and writes `pause_receipt.json`.
The runner exits 0 whether it paused or finished. Read `[SEGMENT] status=` in the log, or the files:
The launcher (`segment_report` in `run_gptrans_levers.py`) checks the files in this order: `early_exit.json` first (status ABORTED, exit 1),
else `training_complete.json` (COMPLETE), else `pause_receipt.json` (PAUSED, resubmit the same command), else UNKNOWN.
Both `early_exit.json` and `training_complete.json` can exist if the watcher fires during the last passes. The launcher then reports
ABORTED, not COMPLETE. When that happens, read the log and `training_complete.json` yourself before treating the run as lost.
Two segments hold 169,200 s of training for about 165,800 s of need, a 2 percent margin, so a short third segment is likely.

## Readout, fixed now
- Score the final EMA (`ema_model.pt`, pass 200) on tail_holdout_v1 exactly once:
  `MOLGAP_GPTRANS_LAYERS=20`, `platforms/local/pcqm_tail_holdout_eval.py`, `--run NAME=<run>/ema_model.pt:3250000`,
  `--dev-range 0:50000`, `--initial-state <init file>`, `--weights-key model` (`ema_model.pt` stores the EMA tensors under `model`),
  and the run's `run_config.json` via `--run-config`, as in decision_CD.md.
  The scorer on this branch has no `--run-config` (lever C was scored with the levers-branch scorer, record `gptrans_c.json`,
  script sha `756227a3...`). Before scoring, put that scorer version in place and check its sha against the record.
- Guard before scoring: load `ema_model.pt` and check that `["optimizer_step"] == 634600` (200 passes x 3,173 steps).
  Any other value means the file is not the final pass: do not score it.
- Tail scoring needs the levers-branch scorer: script sha `756227a3...`, from branch `codex/exp/gptrans-full-levers-20261115`,
  commit `292ceb39c`. Check out that file and verify its sha256 before scoring.
- No snapshot choice, no early-pass pick, no second read.
- Dev and probe curves (`train_log.jsonl`) are descriptive only. They do not pick a model.

## Verdict
- Improvement of 1.5 meV or more against 87.048 (tail <= 85.548): longer training helps at this size.
- Otherwise: no detectable change. A worse score is reported as it is.
- One init, one run: state this with the verdict.

## Maintenance and segments
- IMS maintenance window: Sunday 2026-12-06 09:00 to Monday 2026-12-07 09:00 JST.
- Segment 1 must be submitted by Thursday 2026-12-03 09:00 JST.
- No 24 h segment may start after Saturday 2026-12-05 09:00 JST.
- The v4 `maintenance_guard` is not applied on this route. Nothing in code enforces these dates.

## Early exits (enforced inside the job by a launcher thread that checks `train_log.jsonl` every 60 s)
On a breach the thread writes `early_exit.json` and sends SIGTERM to its own process; the runner then pauses cleanly and the
launcher ends with `[SEGMENT] status=ABORTED`, exit 1. A later segment refuses to start while `early_exit.json` exists.
- NaN or Inf: any non-zero `nonfinite_params` after a pass ends the run. A bad step inside a pass shows at the next pass;
  whether the pinned runner stops on one itself is not verified.
- Loss scaler skips above 1 percent: not applicable. The run is TF32 with no scaler, so there are no skips to count.
- Slow passes: a pass over 1.3 times the median pass time, 3 passes in a row, ends the run (needs 5 timed passes first).
  The first pass of each segment is left out (it holds the VRAM load).
An early exit is recorded as `ABORTED` with the reason. It is not retrained.

## Cost
About 46 A100 h estimated (13.82 h per 60 passes, scaled; not measured for 200). Measured hours come from `sessions.jsonl`.

## Not checked by any code
The v4 launcher refuses any batch but 128, so this job takes the lever route (PBS file plus `jsub -q H`, as job 2004614 did).
No code on this route checks the 24 h limit or the monthly maintenance window. The PBS walltime is set to 24:00:00 by hand,
and whether queue H accepts it is not confirmed. Check the RCCS notice before each segment.

## Deployment (typed by the submitter; nothing here was run)
All paths stay under `/lustre/home/users/sm2/chou`. Layout record: [ims_submission_levers.md](../pcqm_gptrans_full_levers_20261115/ims_submission_levers.md).
1. `mkdir molgap-gptrans-l20-200ep-s42-20261127` (the new ROOT; it must not exist yet).
2. `cp -a molgap-gptrans-levers-c-l20-s42-20261115/code ROOT/code` and `cp -a .../inputs ROOT/inputs`: the same source tree and init lever C ran.
3. Overwrite `code/platforms/ims/gptrans_minus_tail/run_gptrans_levers.py` and `job_levers_c-l20-p200-s42.pbs` with the
   committed blobs (`git show <commit>:<path>`, LF; compare sha256 with the commit record).
4. `sha256sum inputs/gptrans_init_l20_s42.pt` must read `8ee2d6aa...b5e`.
5. `mkdir -p ROOT/data/ogb-train-full`, then symlink `manifest.json`, `.verified_65_shards` and `store` from
   `molgap-gptrans-minus-tail-b1024-20261114/data/ogb-train-full/`. `realpath` of every link and of ROOT must lie inside the chou tree.
6. `cd ROOT && jsub -q H code/platforms/ims/gptrans_minus_tail/job_levers_c-l20-p200-s42.pbs`; resubmit the same line after each PAUSED segment.

## Local rehearsal (RTX 5060 8 GB, 1 shard, committed launcher, `training_workers` 0; no IMS job)
- 20-layer model built by the real runner: 9,529,761 parameters, 20 blocks. With the layer variable unset: 12 blocks, 5,871,201.
- B1024: starts, preflight and recipe lines correct, wall-based pause writes `last_checkpoint.pt` and `pause_receipt.json`.
  The 8 GB card is full at B1024 (0.04 step/s), so B1024 memory is proven only by job 2004614 on an A100.
- B256, 5 passes: pause at step 120 (wall), resume from it, per-pass checkpoints at epochs 1-5,
  `training_complete.json` (5 passes, 975 steps). The stale `pause_receipt.json` stays on disk; `[SEGMENT]` still reads COMPLETE.
  A rerun prints "Already completed" and `[SEGMENT] status=COMPLETE`.
- Watcher (forced breach): `[EARLY EXIT]`, clean pause, `early_exit.json`, `[SEGMENT] status=ABORTED`, exit 1; the next start refuses with exit 3.
- Rule tests on synthetic logs: non-finite, 3 slow passes in a row, 2 slow then recovery, first-pass-of-session exemption, too few passes.
- Not rehearsed: IMS staging, the lever-C source tree (the rehearsal used this branch's `src`), a signal sent from a thread on Linux, queue H at 24:00:00.

## Follow-ups (not done here)
- If more B1024 IMS runs are planned, lift the v4 batch-128 refusal (`platforms/ims/v4_submit/launcher.py`, line 170) and move the
  watcher, `segment_report` and early-exit rules into the v4 driver, so the maintenance guard and checks apply.
- This branch edits shared source (`family_model_ops.py`, `gptrans_bond_local.py`). It must NOT merge to `molgap-desktop` as is.

