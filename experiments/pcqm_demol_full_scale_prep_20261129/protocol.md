# Protocol: DeMol-CIN full-scale input prep (data and memory only)

Date 2026-11-29. Written and committed BEFORE any measurement below. Plan: `D:/molgap-artifacts/plan_demol_full_scale_20261129/plan.md`.

## Scope
Host-memory and input-build work for DeMol-CIN at 3.25M rows (view `ogb-train-full-minus-tail-v1`, rows 0..3,249,999). No training step is touched. No IMS or Kaggle command that writes. No tail, valid or test row or label is read. Only training shards 0000-0015 are probed (SMILES-free topology graphs only). At most 6 worker processes, and no DeMol training run.

## Source
`src/molgap/demol_cin.py` is copied unchanged from `codex/exp/demol-droppath-fast-500k-20261127` (blob recorded in `results/`). Everything the prep changes is a diff on top of that copy. The copy is vendored and clearly marked; the owner branch is not edited.

## Measurement method
- The probe loads K shards exactly as `load_training_data` does (`PackedGraphDataset(path, mmap=True).topology_only()`, wrapped in `ConcatDataset`), then calls `attach_inputs`. One fresh process per K.
- K in {2, 8, 16} (50,000 rows per shard). Peak memory is the Windows peak working set (includes touched mmap file pages, so it is the conservative number). Peak private bytes (peak pagefile) is reported beside it as the anonymous-memory view.
- Fit: peak = a + b * rows by least squares over the three points. Extrapolate to 3,250,000 rows. If a direct 65-shard run is done, it overrides the fit when the two differ by more than 15%.
- Linux ru_maxrss differs from the Windows numbers; this is stated, not corrected.

## Pre-registered thresholds
- **M1 memory.** Projected peak working set at 3.25M rows <= 24.0 GB (0.8 x 30e9 B). FAIL otherwise. Before-fix numbers come from the unchanged copy under the same probe.
- **B1 build overhead.** Per 24 h segment, preprocessing wall <= 5% = 72 min on the IMS host. IMS time is local time x 2.2 (upper end of the plan's 1.8-2.2 range). Applied to (a) a cold build projected to 3.25M, (b) a warm-cache attach projected to 3.25M. The plan's 45 min bar is reported as a second line and is not a gate.
- **C1 byte identity.** For K = 2 and 8: the content hash (sha256 over every `_values` tensor and every pointer tensor, keys sorted, with dtype and shape) of (unchanged build) == (fixed cold build) == (warm-cache load). Two independent cold cache builds of the same shards give identical cache file bytes. A cache entry built from different shard bytes or different code must not be reused.
- **Net lines.** Infra lines are counted as `git diff --numstat` of this branch against `molgap-desktop`, split into (vendored copy) and (prep delta over the copy). The prep delta must be net negative after the proposed deletions are applied, or the shortfall is reported.

## Decision rule
Each gate is reported PASS or FAIL with its number. A failed gate is not tuned afterwards; a new fix needs a new dated entry. `decision.md` states facts only.

## Amendments (dated, written after the first measurement series and before the final series)
The first series ran the fix with a private hashlib digest. It gave a fitted peak working set of 9.7 GB and private 19.2 GB at 3.25M rows, with identical content hashes. These numbers were seen before the amendments below. After that the module was changed to reuse `v4_runtime.state_dict_sha256` (one fewer hashlib file for the infra budget) and to hand shards to workers as plain pickled bytes (no torch shared-memory handoff). All "after" numbers in `results/` come from the final code.
- **A1.** M1 passes only if BOTH projections (peak working set and peak private bytes) are <= 24.0 GB. This is stricter than the first text. Reason: Windows trims the working set under pressure, and private bytes is the closer match to Linux anonymous memory.
- **A2.** A direct 65-shard run (6 workers, tree peak summed over parent and workers) is added. It overrides the fit if the two differ by more than 15%. Pool workers add to the tree peak; the 8-worker IMS default is projected as parent peak + 8 x worker peak.
- **A3.** The host was loaded by other work while the first series ran (CPU 80%), so absolute rows/s are not usable. Build rate is judged from an interleaved ABAB run at 2 shards (vendored module vs fixed module, one process each, same minute). B1 is reported for three paths: serial cold, parallel cold, warm cache.
- **A4.** C1 adds a negative test: the cache key must change with the shard bytes, `MAX_RINGS`, and an edited extraction function (`results/key_negative.json`).
