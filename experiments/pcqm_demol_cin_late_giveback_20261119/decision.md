# DeMol-CIN late give-back: results

Pending. Preregistration: [protocol.md](protocol.md).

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
