# IMS v4 route: 3.25M-row minus-tail view (read-only check, nothing was run on IMS)

Date 2026-11-29. Sources: `platforms/ims/v4_submit/{README.md,launcher.py,dataset_registry.json}`, `platforms/_records/ims/pcqm_fixed_datasets_v1/`, `experiments/pcqm_gptrans_full_levers_20261115/ims_submission_levers.md`, `experiments/pcqm_gptrans_l20_200ep_ims_20261127/protocol.md`, `src/molgap/pcqm_fixed_datasets.py`. `platforms/REMOTE_HANDOFF.md` was not needed because no IMS command was run.

## What exists [M, repo]
- `dataset_registry.json` has four views: `ogb-train-100k`, `ogb-train-500k-scnet-v1`, `ogb-train-1m`, `ogb-train-full`. `ogb-train-full` is manifest sha `3068631c...`, 3,378,606 train rows, 68 shards, development none.
- The v4 start-of-job check (README, "Start-of-job check") requires train rows to end at or before 3,250,000. `ogb-train-full` ends at 3,378,606, so it fails. No other registered view has 3.25M rows.
- `validate_registries` (launcher.py:110-135) loops over every registry entry on every submission. It needs `fixed_root/<manifest>` to exist, to hash to the registered sha, to have `status: complete`, `identity.name` equal to the registry key, and the three sealed-role flags `false`.
- Fixed-root layout (`pcqm_fixed_datasets_v1/README.md`, `root_manifest.json`): hardlinked content store plus manifest views under `subsets/<name>/manifest.json`; `acceptance.json` (job 1484933) content-verified all 231 files of the store, including shards 0065-0067.
- GPT-T full runs on IMS did not use v4 or the registry. They used a separate store, `molgap-gptrans-minus-tail-b1024-20261114/data/ogb-train-full/`, with the local full manifest `7d358a67...` (68 records), the marker `.verified_65_shards`, runner flag `--max-shards 65`, and a launcher check that no shard from 0065 on exists there. Lever and 200-epoch roots symlink `manifest.json`, `.verified_65_shards` and `store` to it. The tail is excluded by the 65-shard cut, not by the manifest.

## Shard identity [M, `results/shard_identity.json`; manifests only, no shard bytes read]
For the 65 train shards 0000-0064, topology and geometry, the three manifests below agree on file path, sha256, rows and bytes:
| Manifest | Where it is used | Records |
|---|---|---|
| `7d358a67...` (local full) | GPT-T on IMS (levers, l20) | 68 + 68 |
| `100716d0...` (minus-tail, local) | GPT-T on Colab; derived from `7d358a67` | 65 + 65 |
| `3068631c...` (IMS fixed-root full; the repo copy hashes to `3068631c` via `git show HEAD:`, the working-tree copy differs only by line endings) | v4 registry | 68 + 68 |
Digest of the 65 topology records: `49159159e2b1...`; geometry: `0ecb82ad6017...`. The only records in the full manifests and absent from the minus-tail one are shards 0065, 0066, 0067.
`100716d0` passes `graph_records` (65 topology records, 3,250,000 rows, role train only), status `complete`, name `ogb-train-full-minus-tail-v1`, sealed flags false. Its `aggregates` field is the placeholder `{"derived": ...}`; `load_training_data` does not read it.

## What has to be added or confirmed
Added (repo, small):
1. One registry entry, key exactly `ogb-train-full-minus-tail-v1` (the identity check compares the name): `manifest: subsets/ogb-train-full-minus-tail-v1/manifest.json`, `manifest_sha256` = sha of the file as placed on IMS. If the local `100716d0` bytes are uploaded unchanged, that sha is `100716d0355e672d42fe50f693c096f5651b75c72fd5ab93667884434d570e5d`. About 4 lines in `dataset_registry.json`. A run spec then lists `dataset_ids: ["ogb-train-full-minus-tail-v1"]`.
2. Order matters: the file must exist on IMS before the registry change ships, because every v4 submission (any dataset) validates all entries.
Placed on IMS (a write; not done, needs the authorised route and approval): that one `manifest.json` under `pcqm4mv2-fixed-v1/subsets/ogb-train-full-minus-tail-v1/`. No data copy and no new hardlinks are expected: the manifest names `store/topology/train/train_shard_00NN.pt` and `store/geometry/...` paths identical to those of `ogb-train-full`, which already resolve in the shared store.
Confirm on IMS before the pre-submit review (read-only, and still unverified [U]):
- How `store/` resolves from a `subsets/<name>/` directory for the existing four views (hardlink or link inside each subset directory, or a root-relative resolver). The new directory must do the same.
- That the 65 physical shard files of the GPT-T store `molgap-gptrans-minus-tail-b1024-20261114` have the sha256 values above. The repo shows that both stores are described by the same shard records; it does not show the physical files are the same bytes. The fixed root is content-accepted; the GPT-T store carries only the `.verified_65_shards` marker.
- That the v4 start-of-job check accepts train stop 3,250,000 with development none (reading of the README text; not run).
Tail exclusion: with the v4 view the tail rows are excluded by the manifest listing only. Shards 0065-0067 stay physically in the fixed store and the job could open them if a different manifest named them; the loader opens only listed files, and requires `source_idx_max` to stay at or below the train stop (3,250,000). GPT-T's IMS route also had a physical cut (65 shards only).

## Cache wiring on IMS (related)
The v4 launcher builds the job environment from fixed keys (launcher.py:514-523: PYTHONNOUSERSITE, PYTHONPATH, OMP/MKL/OPENBLAS threads) and the run spec has no environment field. So `MOLGAP_CELL_CACHE` cannot be set through a run spec today. Without it the compact store is rebuilt in each segment (parallel workers on Linux by default, see decision.md). Minimal fix to make the cache reusable across segments: pass-through of `MOLGAP_CELL_*` keys from the spec into that `environment.update(...)` call (about 3 lines in launcher.py plus the spec validator), with the cache directory under the run directory on Lustre. Not implemented here: it is a v4 launcher change and it is outside the data/memory scope.
