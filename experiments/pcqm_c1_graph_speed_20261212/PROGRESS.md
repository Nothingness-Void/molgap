# C1 graph speed: progress

Branch `codex/exp/pcqm-c1-static-graph-20261212`, worktree `D:/molgap-worktrees/c1-graph-20261212`. Commit only, no push. All work so far ran on the CPU (`CUDA_VISIBLE_DEVICES=-1`).

## 2026-12-12 built

| File | What it does |
|---|---|
| `c1_padded.py` | Padded C1 step. One all-pairs list built on the CPU, valid-pair counts instead of `bincount`, dump slots for padded entries. `C1GraphStep` with modes `orig`, `eager_nosync`, `padded_eager`, `graph`. |
| `c1_graph.py` | CLI. fast_c1 flags plus `--step-mode` and `--profile-steps`. Writes `step_timing.json` with graph counters. |
| `cache_budget.py` | CPU-only residency budget for the real 250K C1 fold. |
| `front_attrib.py` | Front eager-padded arm, run through `probe_front.py` without editing it. |
| `gpu_request.py` | R0, R1, R2 window with a guard, PASS/FAIL gates and `gpu_done.flag`. |
| `test_c1_padded_cpu.py` | One real-flow CPU test. |
| `DESIGN.md`, `GPU_REQUEST.md` | Levers and gates; how to ask for the window. |

## CPU results (G0: PASS)

Real C1 batches in 250K-fold order, B=32 slices, real `ExpectedTask` and `ExpectedEngine`. Four batches: smallest L (has a 0-pair molecule), the batch with the only no-DFT molecule (row 140,686), largest L, partial last (B=16). Every weight is perturbed, and the test asserts nonzero gradients for `dist_in` and all 12 message layers. Padded caps tested at +0 and at +7 edges / +11 pairs.

| Check | Max loss rel diff | Max grad diff (per tensor, vs max abs g) | Limit |
|---|---|---|---|
| fp64, dropout off, padded_eager vs orig | 0 | 2.2e-15 | 1e-10 |
| fp32, dropout off, padded_eager vs orig | 0 | 2.7e-7 | 1e-6 |
| fp32, dropout on, same seed, padded_eager vs orig | 0 | 3.2e-7 | 1e-6 |
| fp32, dropout on, eager_nosync vs orig | bitwise | bitwise | bitwise |
| 3 optimizer steps, fp64, dropout off | worst weight rel diff 2.1e-16 | | 1e-10 |

Graph mode on CPU raises `RuntimeError("C1GraphStep capture needs CUDA; use mode='padded_eager' on CPU")`. `pack_bytes` matches the bytes of the arrays actually built. A scratch run of the real `ExpectedEngine.run` through the CLI hook (CUDA calls stubbed) gave equal per-pass train loss in `padded_eager` and `eager_nosync`.

Deviations from the first plan: the test loads the full 500K fold (shard 0 has no no-DFT molecule), uses B=32 slices (real max L is 20), and monkeypatches `Tensor.float` for the fp64 case (both paths round to fp32 at `.float()`).

## cache_budget (250K rows, 977 batches, 16 keys)

| Resident on GPU | GB |
|---|---|
| Device batches | 0.562 (cache gate estimate 1.572) |
| Shortest paths, degree, padding | 0.435 |
| Pair lists and bins (orig, eager_nosync) | 1.408 |
| C1 pack, owned | 0.615 |
| Total, orig with cache | 2.405 |
| Total, padded_eager | 1.612 |
| Total, graph | 1.618 |

Graph activations and pool are not counted. 12 graph keys (B=256, L=7 to 18). 6 eager batches per pass: B=144 L=20 (1), L=6 (3), L=5 (1), L=4 (1). Int16 spatial would save 0.30 GB.

## Untested on GPU

- CUDA graph capture and replay of the C1 step (two backbones, `index_put` into the dump row, M1 dropout).
- `--profile-steps` (profiler field names, `sys.exit(0)` inside the loop).
- `front_attrib.py` (the eager-padded arm, the `padded.attach` swap).
- The real run of `gpu_request.py` (guard, parsing of logs, gate code). The gate code ran only on fake data.
- Memory: 1.6 to 2.4 GB resident plus activations against a 4.9 GB cap.

## Note on the speedup log

`experiments/pcqm_stage1_speedup_20261212/PROGRESS.md`, lines 50 and 51, are stale. They say `window.py` and `graph_rng_test.py` never ran on GPU. They did run. That file is not edited here.

- 12-12 20:58 JST: CPU test was flaky (fp32 bitwise check failed 1 of 4 runs): multi-thread CPU sums. Fixed with torch.set_num_threads(1); 3/3 script runs and 1 pytest run pass. GPU not used yet. Waiter script waits for the card (mirror fold and electronic-aux gone, VRAM<3 GB x3 min), then runs the guarded request.
- 12-12 21:36 JST: electronic_aux_done.flag written 21:23, but the mirror chain started another C1 job (c1_mirror_control, ~134 s/pass x 40, est. done ~23:00). Card has 4 GB used, so the 5 GB free guard refuses. Waiter keeps waiting; no other session job touched. Plan after: speed request (~40 min), then ACC-1 inference (~10-15 min).
- 12-13 01:27 JST: NOT RUN. The card has been free since 22:27 (VRAM ~1.5 GB, util 1%, no c1_cf2/aux_front). The waiter never fired: when zero jobs match, PowerShell `.Count` prints an empty string, and `${jobs:-9}` turns that into 9, so `jobs <= 1` never held. My bug, found at the 01:25 report. No `results.json`, no `gpu_done.flag`, no speed numbers, no equivalence gates checked. ~3 h of free card lost. Per the 01:25 instruction, no GPU job was started in this step. The ACC-1 waiter waits for this log, so it also never started.
- 12-13 01:29 JST: user approved both runs (and the ACC-1 selection rows). Stopped the two stuck waiters (by PID). New chain script `D:/molgap-artifacts/chain_20261213.sh`: job count via a .ps1 that never prints empty (CPU-checked: 0 idle, 2 with a dummy `c1_cf2.py` process). First start was refused by my guard: on Windows `nvidia-smi --query-compute-apps` lists desktop apps (explorer, Edge, WeChat...), so "any app" always refused. Guard now refuses only on a python GPU process. Second start 01:29:29: R0 running. No other session's process was touched.
- 12-13 01:45 JST: GPU request done (16 min). Passed: both determinism preconditions (orig repeat and front repeat bitwise); padded vs orig weight diff 1.2e-6 <= noise floor (R2 orig a vs b: 1.5e-5); padded_eager dev MAE equal to orig on all 4 passes (100.577 / 99.709 / 99.244 / 99.893, |delta| <= 0.05). Front: eager_padded vs eager_unpadded differ by 3.4e-3 (padding effect, same size as the earlier noise floor 0.004); front graph_padded == eager_padded bitwise, so front capture itself is exact. Both C1 graph runs crashed with CUDA OOM at C1_MEMFRAC=0.6 (4.76 GiB: cache 3 GB + graph pool 1.9 GB). R0 `gpu_kernel_ms_per_step` came out 0.0 (profiler recorded no kernel time), so its gate is now MISSING, not PASS; the R0 enqueue 116.6 ms vs wall 117.0 ms still says C1 is launch-bound.
- 12-13 02:05 JST: graph rerun at C1_MEMFRAC=0.75, only R1_c1_graph and R2_c1_graph (added `--names`). Gates: graph == padded_eager bitwise FAIL (max weight diff 4.2e-7, far below the 1.1e-5 noise floor; dev MAE identical on all 4 passes, so G1 dev-delta PASS); speed >= 1.15x FAIL, ratio 0.939 over passes 2-4. Pass times R2 (s): orig 13.8/11.7/11.7/12.1 and 13.7/11.9/11.8/11.8; graph 16.8/16.5/10.64/10.64. Pass 2 still pays capture (16.5 s); steady state (passes 3-4) is 10.64 vs ~11.8 = 1.11x (-10%), below the 1.15x gate. Enqueue per step 91.6 ms (graph) vs 121.2 ms (orig): the graph removes only part of the host cost; the rest is eager eval/stat code outside the graph. Graph VRAM +0.5 GB (peak 3.0 vs 2.5 GB).
- Verdict by the written rules: graph line DROPPED (bitwise FAIL and speed FAIL). Steady-state 1.11x is exploratory and is not a pass. No G2 run. Not claimed: a 10% steady-state gain needs 2 warm-up passes (+11 s once) and a looser bitwise rule, which was not pre-registered. Eval-every-3 (-6.7%, bitwise) and the static cache (-4..-6%) from the other session stay the only adopted C1 levers.
