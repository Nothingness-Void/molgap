# DeMol-CIN late give-back: results

Status 2026-11-20 (updated): arm A finished on the fourth launch; arms B and C not run; no terminal acceptance or RML closure yet. Preregistration: [protocol.md](protocol.md).

## Infrastructure event (2026-11-19)

Arm A (a36, seed 42) was interrupted twice before any training step: PIDs 56368 and 39396. The run lock was removed and the logs were 0 bytes. These are infrastructure events, not scientific results. The old `v1\output\` folder is kept as interruption evidence. The relaunch writes to `v1\output-relaunch\`.

## Third preflight interruption (2026-11-19 JST)

- PID `44816` started at 20:31:03.185290 JST. After about 58 minutes,
  the process held about 2,830,000 handles and the host stopped responding.
  The user rebooted. No training result was produced.
- Correction: the previous note says the lock was removed, but
  `v1\output\active_process.json` still exists. Preserve both old output
  directories and their lock files as incident evidence.
- Execution difference: set `training_workers=0` for Windows spawn with
  `attach_inputs`. The main-process batch sampler keeps the same row order;
  the recipe and model are unchanged. Expect about 9% more time per update
  than the worker-enabled path; the guarded run has not measured it yet.

## Arm A (a36) result recorded 2026-11-20

Facts read from `D:/molgap-artifacts/runs/local-pcqm-demol-cin-late-giveback-a36-100k-20261119-s42/v2/` (guarded run with `training_workers=0`, `prepared-spawn-fix`):

- Completed 36/36 passes, 28,116 steps. Best EMA0.999 dev MAE 135.948 meV at pass 27; pass 36 (final) 137.101 meV; online train MAE 61.5 meV.
- Protocol arithmetic (descriptive, not a verdict): improvement = 134.635 - 135.948 = -1.31 meV (threshold in `protocol.md`); give-back = 137.101 - 135.948 = +1.15 meV.
- `offline-float32-acceptance/report.json` exists. The guard process (PID 4708) logged exit code 1 at 2026-11-20 00:35 JST after 5135 s, about 20 minutes after `selected_model.pt` was written; its stdout and stderr are empty and the cause is not established. Training state is `complete`.
- Closing this arm still needs: role/cost record and a decision against the protocol rule.

## Arms B and C

Not run. Blocker: their `spec.json` files predate the `training_workers=0` fix; only arm A has `prepared-spawn-fix`. Run `prepare` with the fix for `wd2/` and `s43/` first. Earlier Windows spawn hang (three interrupted preflights of arm A, 2026-11-19, PIDs 56368, 39396, 44816) is the reason for `--training-workers 0`; it is now available. Local GPU is currently busy with other work.
