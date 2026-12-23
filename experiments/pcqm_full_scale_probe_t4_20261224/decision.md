# Decision: full-scale polar-H training fits a T4 at batch 1024 in compiled mode (speed and memory probe)

Infrastructure measurement, 2026-12-24. No accuracy claim, no default changed, no full-scale training submitted.
Outcome `INFRASTRUCTURE_ONLY`. Numbers: `result.json`, `evidence/`. Closed 2026-12-24 as a retrospective
measurement record and merged into `molgap-desktop`. It has no finalized RML terminal: the trajectory is
`retrospective_partial` and `rml finalize` takes prospective trajectories only, so the closure gate's evidence and
RML-terminal checks do not pass.

## Data

`polar_h_3250k.pt` (`D:/molgap-artifacts/polar-h-full-prep-20261224/`): rows [0, 3,250,000), 4,462,904 polar H,
5 rows without DFT coordinates (no H added there), 0 coordinate, element, bond-length or per-atom H-count mismatches,
first 550,000 rows equal to `polar_h_550k.pt` array for array. Full scale: 50,407,907 nodes, 103,496,418 directed edges,
3,174 batches of 1024 a pass (the last holds 848), widest batch 30 atoms (20 heavy), 21 distinct batch shapes.

## Measured on Tesla T4 (torch 2.11, batch 1024, FP32, compiled forward)

| Stage | mean ms/step | s/pass | passes | training hours | widest batch: ms, VRAM reserved | cold compile s |
|---|---:|---:|---:|---:|---|---:|
| M1 front | 478 | 1,517 | 35 | 14.7 | 739, 14.5 GB | 256 |
| M2 pretrain | 443 | 1,405 | 50 | 19.5 | 715, 14.7 GB | 240 |
| C1 finetune | 646 | 2,051 | 20 | 11.4 | 953, 14.6 GB | 324 |

- Each shape fits as one batch; no accumulation. Highest reserved VRAM 15.3 GB (M2) of 15.6 GB, with a 1.57 GB
  ballast standing in for the rest of the full store. Shapes ran widest first on a fresh allocator. A shuffled order
  was not tested: the 848 x 30 batch (13.9 to 14.3 GB allocated) may then meet a fragmented pool. Before a full run,
  test a shuffled pass, `expandable_segments`, or running that one batch as 2 x 424.
- Host RAM peak 3.4 GB a lane.
- `graph_compile` with every shape captured: out of memory for M1 and M2, also without the widest shapes (captured
  graphs held 8 to 12 GB of private pools). C1 was not run (time budget). Fewer captured buckets were not tried.
- Pause and resume: `train_325m_tgt.train` on 30,720 rows, eager, M2 and C1: paused after pass 1, resumed, completed
  pass 2 (checkpoint 95 MB, 0.2 s to load). M1 compiled reload: same next loss, weights within 6e-8 after one step, no
  second compile.

## Not measured (extrapolated)

A pass is the sum of 8 timed steps per shape, weighted by batch count; no real full pass ran. Real passes have run
above such sums before (M2 361 s against 327 s in `pcqm_step_graph_20261223`; compiled C1 about 6 % above its step
timing), so read the 45.7 card-hours as about 45.7 to 50. Shapes were filled from 500K rows: same batch shapes, other
molecules; the 500K rows reach width 29, so the 30-wide batch was padded. Loading the full 3.25M store from a Kaggle dataset, the pass-end
checkpoint of a real run, and hours of continuous running were not timed. FP16 and plain `graph` were not run.

## Sessions and quota (planned from the numbers; whole passes only, 9 h sessions)

The pair runner's GPU defaults take 1,200 s slack and 900 s startup off the cap; a full run should set
`slack_seconds` and `startup_seconds` in its pair file. Card A runs M1; card B runs M2, then C1 once both are done.

| training time per session | step time | sessions | session hours billed |
|---|---|---:|---:|
| 31,500 s (override, start-up 900 s in all) | measured | 4 | 31.9 |
| 31,500 s | +10 % | 4 | 34.9 |
| 29,800 s (runner defaults plus load and compile) | measured | 4 | 33.8 |
| 29,800 s | +10 % | 5 | 37.7 |

With the override at measured speed: M1 1-20 and M2 1-22; M1 21-35 and M2 23-44; M2 45-50 and C1 1-11; C1 12-20.

Quota on 2026-12-24: kaggle1 showed 45.0 h total for the week, kaggle2 and kaggle3 30.0 h. If kaggle1 still has 45 h
after the 12-26 refresh, one chain fits on it and `resume.kernel` works throughout. On a 30 h account it does not fit:
C1 goes to a second account (M1 and M2 checkpoints as a dataset) or waits a week. Re-read the totals after the refresh.

## Missing before a full-scale submission

1. A packed store with the H nodes (overlay merged into `pcqm_325m_minustail_store.pt`), with a new manifest and hash.
   The probe merged 500K rows in the kernel only.
2. An M1 stage on the packed store. `train_325m_tgt.py` has M2, M3 and C1; the IMS M1 trainer reads sidecar shards and
   is the 60-pass hydrogen-supervision recipe. The probe's M1 step (`Stage1Task.loss` on `build_batch`) ran.
3. A compile switch in `train_325m_tgt.py`, recorded in the checkpoint identity (`fast_run.py` does not reach it).
4. A stop at a pass boundary before the session ends: a pass is 23 to 34 min and a mid-pass stop discards it.
5. Recipe choices: C1 `lambda_denoise` 0.1 (adopted on 500K) against 0.5 in the full config; M1 learning rate and
   passes at batch 1024. `tf32` in the config has no effect on a T4.
6. Kaggle packaging: a pair lane, the full store and overlay as datasets on the running account (the store's metadata
   names `nothingnessvoid`; access from the other accounts was not checked), `m1_final_ema_sha256` in the manifest.

Open before an accuracy-bearing full run: compiled accuracy is untested for M1 and M2, and C1 has one seed
(`pcqm_fast_backbone_500k_20261223/decision.md` asks for a second).

## Run record

Kernel `kaseichou/molgap-full-scale-probe-t4`. Version 1 (commit `3686d4c3`) did nothing: the pair runner's GPU
defaults left 252 s a lane at a 0.66 h cap. Version 2 (commit `61f3984a`) ran 26 min. kaggle2 quota went from 1.61 h to
1.15 h for both. No tail, official valid or test row was read.
