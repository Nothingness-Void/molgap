# Decision record (facts only), 2026-11-29

Thresholds are those in `protocol.md` plus amendments A1-A4. Windows, 31 GB host, loaded by other work during the runs (CPU about 80%), so absolute rows/s are lower than a quiet host. Probe: `probe.py`; raw numbers: `results/*.json`; fits: `results/fit.json`.

## M1 host memory (threshold: both projections <= 24.0 GB)
Metrics: peak working set (WS, includes touched mmap file pages) and peak private bytes (Windows peak pagefile/commit). Linux ru_maxrss was not measured.
| | before (vendored module) | after (fix) |
|---|---|---|
| 2 shards, WS / private | 1.53 / 2.97 GB | 1.42 / 3.04 |
| 8 shards | 4.01 / 5.65 | 2.10 / 4.32 |
| 16 shards | 5.51 / 8.90 | 3.27 / 6.61 |
| Fit to 3.25M rows, WS | 19.4 GB | 9.8 GB |
| Fit to 3.25M rows, private | 29.6 GB | 19.1 GB |
| Direct 65 shards (3.25M rows), 6 workers, cold | not run | WS 7.93, private 19.40, process-tree sum 9.17 GB |
| Direct 65 shards, warm cache | not run | WS 9.52, private 19.39 |
The fit and the direct run agree on private (1.5%); the fit over-predicts WS by 23%, so the direct value controls (A2). Result: PASS on both metrics (19.4 GB private, 7.9 GB WS; warm WS 9.5 GB). The planner's 28 GB was not reproduced as such: before-fix private is 29.6 GB, WS 19.4 GB, because the real loader uses mmap (the planner probe loaded eagerly). The Linux mechanism (mmap pages in RSS and cgroup, unmapped by release) is not measurable here: not measured. 8-worker IMS tree peak is not measured (6 workers: 8.3 GB at 8 shards, about 1.0 GB per worker); the 65-shard tree peak with 6 workers was 9.2 GB.

## B1 build overhead (threshold: <= 5% of 24 h = 72 min on IMS; IMS = local x 2.2)
- Parallel cold, 65 shards, 6 workers: 404 s, 8,044 rows/s on the loaded host. x2.2 = about 15 min on IMS with 6 workers. Linux spawn Pool is not tested; 8 workers not measured.
- Warm cache, 65 shards: 42.3 s local (x2.2 = about 1.6 min).
- Serial cold: not measured at 65 shards. Quiet-host rate of the vendored module 1,777-1,868 rows/s at 2 and 8 shards gives 29-30 min local, about 65 min on IMS (under 72, over the 45 min bar). Loaded-host serial rates were about 1,000 rows/s and are not used.
- Interleaved ABAB, 2 shards, vendored vs fixed, serial: old 1,226 and 1,682 rows/s; new 1,597 and 1,722. No slowdown shown.
Result: PASS for parallel cold and warm; serial cold passes only on the quiet-host basis.

## C1 byte identity
- Content hash (all values and pointer tensors) of vendored build == fixed cold == warm cache: identical at 2, 8, 16 shards (`e6218818`, `62440a96`, `c7a09d88`), and cold-parallel == warm at 65 shards (`1d397839...`). A vendored 65-shard hash was not run.
- Cache file bytes: serial vs 2-worker parallel at 2 shards, and serial vs 6-worker parallel at 8 shards: identical (`results/cache_identity_K*.txt`).
- Key negative test: key changes with another shard, MAX_RINGS 15, an edited extraction function (`results/key_negative.json`). Result: PASS.

## Cache design (in `src/molgap/demol_cin.py`)
One compact store per base shard, key = sha256(shard tensors + source of the extraction functions + ring caps + torch version + platform). Files are written atomically (tmp then rename) and hold their own tensor digest, verified on load. Cache dir from env `MOLGAP_CELL_CACHE` (unset: temp dir, nothing kept). Workers from `MOLGAP_CELL_WORKERS` (default: 1 on Windows, min(8, cores) on Linux), spawn Pool, shards passed as plain pickled bytes. Each base shard is released once packed. The final store is filled into preallocated tensors (no second copy). Resumable: existing valid files are skipped.
Not done: the v4 launcher cannot set the env var (see `ims_view.md`); without it every segment rebuilds (parallel, about 15 min projected).

## IMS view (details in `ims_view.md`)
v4 has no 3.25M-row view; `ogb-train-full` (3,378,606 rows) fails the start check. Minimal change: place the local `100716d0` manifest at `subsets/ogb-train-full-minus-tail-v1/manifest.json` on IMS first, then add registry key `ogb-train-full-minus-tail-v1` with `manifest_sha256` `100716d0355e672d42fe50f693c096f5651b75c72fd5ab93667884434d570e5d`. Shard records 0000-0064 are identical in `7d358a67`, `100716d0`, `3068631c` (`results/shard_identity.json`). Not verified: physical IMS file bytes, how `store/` resolves in subset directories, v4 start check on this manifest. Not run on IMS.

## Infra budget
`infra_budget.py` on this branch: src_py_files 281/280, src_py_lines 98,017/97,405 (OVER); hashlib files 86/86. The overage is the vendored module (+540 lines, +1 file) and the prep delta. Delta over the vendored copy: +129 / -57 lines in `demol_cin.py` (net +72); not net-negative. Offsets proposed, not applied: src modules referenced only by closed experiments (scan, no refs in src, tests, platforms): `pcqm_k1_gptrans_fusion.py` 783 lines, `pubchemqc_direct_training.py` 322, `pubchemqc_pair_gps_2d_benchmark.py` 343 (total 1,448 lines, covers +612 and +1 file if two or more are removed and the module is added once). Needs user approval and archive routing.

## Not measured
Linux/IMS memory and spawn Pool behavior; 8-worker tree peak; serial cold at 65 shards; vendored 65-shard hash; launcher env pass-through; the rehearsal checklist items 6-9 of the plan.
