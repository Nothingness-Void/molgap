# ACC-1 progress (JST)

## 2026-12-12 21:30 code and CPU smoke
Done (all on CPU, CUDA_VISIBLE_DEVICES=-1, workers 0, no GPU, no tail row, no official valid):
- `make_members.py` -> `members.json`: 13 fronts + C1 back (sha256, size, arch read from each checkpoint's own identity) + the soup member. Excluded by the task owner: teacher (3.25M training rows, so it covers Sel and dev rows), m1_full (full-set model), foldB, c1_crossfit, c1_control, c1_mirror_* (diagnostic arms with other row splits; row coverage inside [0,500000) is not shown), n250k, n100k (smaller-data arms).
- `verify_inputs.py` -> `inputs_check.json` (pass). Store topology shards 0000 and 0010 equal the fixed-set shards tensor by tensor (x, edge_index, edge_attr, random_walk_pe, y, source_idx, split_code, smiles_sanitized, slices) and the model batches are identical. Fixed shard 0010 has the same sha256 as the full-store geometry shard 0010. Labels of all 50,000 dev rows and all 50,000 Sel rows equal the raw CSV homolumogap (max diff 4.8e-07 eV, float32 rounding; exact after float32 cast). Sel shard sha256 6d4f10a5... matches the manifest.
- `predict_members.py`: pure-2D loader (same batching as sidecar.Cohort: seed-42 permutation, stable size sort; no pos, no valid_mol, no random_walk_pe), device-aware front/back loaders (arms.load_model has a hard `.cuda()`), RAM/VRAM guards, row guard, resumable npz, `--check-dev`, `--load-only`.
- `select_and_score.py`: the frozen rule. Tested once on synthetic data (fake preds, reversed dev order, one failed check): selection, freeze hash, bootstrap, refusal of a second run and `--force-rescore` all behave.
- Load-only check: all 14 members build with strict state-dict loading (`smoke/load_check.json`).
- Smoke, 256 rows, both row sets, all 14 members (`smoke/`): every recorded-reference member passes (|delta MAE| 0.001-0.007 meV, max per-row diff 0.2-0.5 meV; CPU fp32 vs recorded GPU runs and a different batch composition). soup@fine matches c1fine_soup (delta -0.0014 meV), which also confirms its front is the local `fine` checkpoint, not `fine_s43`. Speed: 0.7-1.9 s per 256 rows per member on 6 CPU threads.
- D3: superseded by the 12-12 follow-up below (now built).

## 2026-12-12 22:30 follow-up: one row standard, sub20m and D3 added (20 members)
- Standard applied to all families: training went through Cohort role=train on the fixed manifest (sha 630d3004...), which raises unless rows are [0,500000) (sidecar.py:82,84,97 in neural_dist; D3 sidecar.py:81,95-117; sub20m train_sub20m.py:328 -> engine.py:219-225); identity rows=null; inference only to_device_pure2d (D3 eval_gates.py:152,184,199). Config-level evidence only, same as the C1 members. "3D-trained" is not an exclusion reason.
- Added: u1_unified, s3_smallA_bigB, s3_smallA_bigB_sigma020, s3_A1_M2 (sub20m), d3full_s42@m1_molmean, d3full_s43@m1_molmean. All six pass: strict load; 256-row CPU dev MAE equals the stored dev predictions (|delta| <= 0.00006 meV, max per-row 2e-6 eV). Sel 256-row forward also runs. Fronts of the S3 arms and the M1 sampler of D3 are the same checkpoints the original evals used (sha checked against gate3 json).
- `family_runner.py` runs each family in its own subprocess (module-name clashes). sub20m imports use this worktree's src because the archive worktree src lacks `molgap.family_training_recipe`. D3 cells are rebuilt from topology with `extract_cellular_complex` (same function as the cache) because no cache exists for Sel rows.
- Rule step 2 changed before any full prediction: one member per (front checkpoint, back recipe) pair. Tested once on synthetic data (soup@fine over c1@fine, one D3 seed, c1@m1_molmean and D3 both kept).
- cuda guards: matmul fp32 / TF32 off (as c1_eval.py and c1_soup.py, which set none); soup@fine and c1@fine run first and an automatic abort (exit 3) follows a failed full-dev check.
- Heterogeneous backs were added, so the 89.1-89.3 expectation stays but is weakened in DESIGN.md.

## Open risks
- The cuda path is untested (no GPU use allowed so far); first member of the GPU run will show.
- CPU vs GPU numerics: 256-row max per-row diff was up to 0.5 meV; the 0.05 meV MAE tolerance should hold at 50K rows but is not proven.
- Row coverage is config-level evidence (engine cohort + checkpoint identity), not a per-row log.
- The Sel ranking may not carry over to dev (different 50K slice). The first 256 rows of a shard are easy (about 71 meV vs about 91 on all dev), so small slices say nothing about Sel vs dev.
- Shared back C1 means correlated errors; the expected 89.1-89.3 may not be reached (DESIGN.md).
- The family runners and the cuda path are untested on GPU; D3 cell build time for 50K Sel rows was not measured (256-row smoke only).
- Needs user approval for the Sel rows and a free GPU (GPU_REQUEST.md).
- 12-13 01:27 JST: NOT RUN. The ACC-1 waiter waits for the speed waiter's "gpu_request exit" line, which never came (speed waiter bug: empty job count read as 9). No predictions, no selection, dev not scored. Card free since 22:27.
- 12-13 02:00 JST: DONE, scored once (user approved the Sel rows 12-13 01:26). Selected by the pre-frozen rule on rows [600000,650000): c1@fine, d3full_s42@m1_molmean, u1_unified, s3_smallA_bigB (4th added: Sel gain 0.68 >= 0.5). Dev MAE 86.522 meV vs soup 90.327 (gate 89.33): PASS. Paired block bootstrap vs soup: mean -3.804, 95% CI [-4.440, -3.143], upper bound < 0: PASS. Extra: equal mean of all 20 members dev 87.592. Best single Sel 107.5 -> set 101.6. selection sha256 34f490a3...; files in D:/molgap-artifacts/acc1-ensemble-20261212/. Caveats: Sel and dev are different 50K slices; the pool is mostly one family sharing a C1 back (error correlation); this is an ensemble of 4 models, so inference cost is 4x; not a single-model gain. Tail not touched, official valid/test not touched.
