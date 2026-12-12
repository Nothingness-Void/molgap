# GPU request: C1 graph step

## Command

From the worktree `D:/molgap-worktrees/c1-graph-20261212`:

    python platforms/local/run.py --script experiments/pcqm_c1_graph_speed_20261212/gpu_request.py -- --i-have-approval

Use the venv python. Add `--only R0 R1 R2` to run part of it, `--budget-min 60` to cap the window (default 60). `--dry-run` prints the plan and touches nothing.

## What runs

All runs use train rows 0 to 25,599 of shard 0 and the first dev shard (`--light`). No tail rows. No official valid or test.

- **R0, about 5 min.** C1, eager, static cache. After pass 1 it profiles 30 steps and writes `gpu_kernel_ms_per_step`, `enqueue_ms` and `wall_ms`.
- **R1, about 20 min, deterministic.**
  - C1, 4 passes: `orig`, `orig_2` (repeat), `padded_eager`, `graph`.
  - Front, 3 passes: `eager_unpadded`, `eager_unpadded_2` (repeat), `eager_padded`, `graph_padded`.
  - Records EMA sha, max weight diff, dev MAE per pass.
- **R2, about 15 min, non-deterministic.** C1 `orig` twice (noise floor and timing) and `graph` once. Same rows, 4 passes.

Total about 40 min. Ask for a 60 min window.

## GPU needs

- `C1_MEMFRAC` is 0.6, a cap of 4.9 GB for each run.
- The guard needs at least 5 GB free, CUDA available, and no other compute app.
- Today other jobs use 6.6 GB, so the guard refuses (exit 2) and prints what it saw.
- The script writes `gpu_done.flag` when it ends. Output is in `D:/molgap-artifacts/c1-graph-speed-20261212/`.

## What each result decides

- **R0.** Is the graph worth it? If GPU kernel time is above 0.87 of the step wall time, stop the graph line.
- **R1.** G1 equivalence (see `DESIGN.md`) and the front attribution: eager-unpadded vs eager-padded shows the padding effect, eager-padded vs graph-padded shows the capture effect.
- **R2.** Speed (graph at least 1.15x orig, passes 2 on) and the noise floor for the weight-diff gate.

`results.json` holds a PASS, FAIL or MISSING for each gate under `gates`. MISSING means an input run did not finish.

G2 (full length, 2 seeds) is a separate later request, about 2 to 3 hours.
