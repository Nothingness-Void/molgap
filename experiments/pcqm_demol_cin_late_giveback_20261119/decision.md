# DeMol-CIN late give-back: terminal decision

Preregistration: [protocol.md](protocol.md) (frozen before run A). Local RTX 5060, seed 42, 100K train rows and 50K internal development rows. Official validation, official test and the tail holdout were never read.

## Arm A (`a36`) — INCONCLUSIVE

Run `local-pcqm-demol-cin-late-giveback-a36-100k-20261119-s42` (guarded v2, `training_workers=0`, prepared-spawn-fix), source commit `ee39e5ed6`. Metrics read from the canonical trace and the mechanically verified offline report (`v2/output/demol_cin/canonical_trace.json`, `v2/offline-float32-acceptance/report.json`):

| Metric | Value |
| --- | ---: |
| Best EMA0.999 dev MAE | **135.948434472 meV** (pass 27) |
| Pass-36 (final) EMA0.999 dev MAE | **137.101143599 meV** |
| Give-back (final − best) | **+1.152709126 meV** |
| Improvement vs 134.635 control best | **−1.313434472 meV** |
| Online train MAE, last pass | 61.499482647 meV |

36/36 passes, 28,116 steps, 3,598,848 presentations, status `complete`. Guard exited with code 1 at 2026-11-20 00:35 JST about 20 minutes after `selected_model.pt` was written; stdout/stderr empty and cause unestablished. Report status `MECHANICALLY_VERIFIED`, `scientific_acceptance` `NOT_EVALUATED`.

Protocol rule: a trial supports "overfit is fixable" only if improvement ≥ 3 meV and give-back < 1 meV. Arm A gives improvement −1.31 meV and give-back +1.15 meV, so it does **not** support the fix, but give-back sits just above the 1 meV line and arm C (the noise arm) was not run, so seed noise is unmeasured. Closed **INCONCLUSIVE**.

Arm A is **superseded** by the already-closed 500K DropPath 0.10 study `pcqm_demol_droppath_fast_500k_20261127` (trajectory `T-pcqm-demol-droppath-fast-500k-20261127-s42-droppath010`, `POSITIVE_BELOW_GATE`), where stochastic depth cut EMA0.999 give-back to **0.603735 meV** at 500K — i.e. the give-back question was answered at the material scale, making the 100K seed-42 trial moot.

Evidence: [evidence/arm_a_summary.json](evidence/arm_a_summary.json).

## Arms B (`wd2`) and C (`s43`) — NO_TRAIN

Cancelled before any training run: their `spec.json` files predate the `training_workers=0` Windows spawn fix and were never prepared; no local GPU time was assigned. No training run, no metrics. Closed **NO_TRAIN**. Because C did not run, seed noise for arm A remains unmeasured, as the protocol requires the report to state.

## Scope

No adoption, successor, retry, full training, or protected-role use follows. The 500K DropPath closure remains the operative evidence for the late-give-back question.

## Prospective trajectory paths

- `experiments/pcqm_demol_cin_late_giveback_20261119/prospective/a36/trajectory.json` (v1 planning record; plus `prospective/a36/costs/cost-T-local-pcqm-demol-cin-late-giveback-a36-100k-20261119-s42-demol_cin-planned.json`)
- `experiments/pcqm_demol_cin_late_giveback_20261119/prospective/a36-spawn-fix-v2/trajectory.json` (guarded v2 planning record; plus `prospective/a36-spawn-fix-v2/costs/cost-T-local-pcqm-demol-cin-late-giveback-a36-100k-20261119-s42-demol_cin-spawn-fix-v2-planned.json`)
- `experiments/pcqm_demol_cin_late_giveback_20261119/prospective/rml_decision_snapshots/b8d932344c56860aab6d459f48d4ff6bdd8d1e3c7b379b72017b052b4b51b46f.json`
- `experiments/pcqm_demol_cin_late_giveback_20261119/prospective/rml_decision_snapshots/ef3835f20bac043331626d66cd5b16fcb5d4f80fb7c0cd5ec310b5b98c0e0d7d.json`
