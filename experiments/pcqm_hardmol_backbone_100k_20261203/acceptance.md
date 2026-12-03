# Mechanical acceptance (no science here)

One direct-push Kaggle kernel, one T4x2 session, version 1, status COMPLETE. Rules and thresholds:
[protocol.md](protocol.md). Numbers: [evidence/](evidence/).

## Retrieval

| Item | Value |
|---|---|
| Kernel | `kaseichou/molgap-hardmol-backbone-100k-1203-a` (account kaseichou, Kaggle 2), id 149290199, version 1 |
| Requested slug | `kaseichou/molgap-hardmol-backbone-100k-20261203-a`; the platform returned the slug above ([push-a.json](receipts/push-a.json)) |
| Retrieved to | `D:/molgap-artifacts/hard-mol-backbone-20261203/kaggle2-a-output/` (observed 2026-12-03T10:04:00Z, `scheduler_status` COMPLETE, `latest_version` 1) |
| Files | 177 entries; 176 `RETAINED`, plus `_kernel_log.json`; per-file SHA-256 in [retrieval_a.json](evidence/retrieval_a.json); every local file matches its recorded SHA-256 (0 mismatches, 0 missing) |
| `kernel.py` SHA-256 | `dde2626192681a1916dde2c69e62820f784343184abd4333164aad92be0c079e` ([push-a.json](receipts/push-a.json), [build-a.json](receipts/build-a.json), and the launch check) |
| Kernel metadata SHA-256 | `867136578582092c8fffe42b43626ffe7a5946adc55ea78614aa563be7938394` |
| Source commit (build receipt) | `3efd4238c98f67909440153e0cb71945fc9beaec`; launch check approved commit `522f940907fdd560d4e2cce232291215ec6fb8d0` |
| `PAUSED.json` | none: all four chains finished |
| Session wall (last log time) | 3,784.4 s = 1.0512 h (plan: 1.8 h) |

The latest-version output was downloaded; the push receipt names version 1 and no later version was pushed. The
retrieval record says `scientific_acceptance: false`: that flag belongs to the retrieval tool; science is in
[decision.md](decision.md).

## Checks (script: [check_acceptance.py](evidence/check_acceptance.py), output: [acceptance_check.txt](evidence/acceptance_check.txt))

| Arm | Params | Log passes (1..60) | Train rows | Finite (log, preds) | Pred files | Max abs(pred MAE - logged dev MAE) |
|---|---:|---|---:|---|---:|---|
| `primitive` | 5,039,169 | 60 | 100,000 | yes | 60 | 3.5e-08 eV |
| `atom` | 5,045,505 | 60 | 100,000 | yes | 60 | 3.4e-08 eV |
| `primitive_hold` | 5,039,169 | 60 (1-40 copied from base) | 100,000 | yes | 20 (41-60) | 1.6e-08 eV |
| `atom_hold` | 5,045,505 | 60 (1-40 copied from base) | 100,000 | yes | 20 (41-60) | 2.4e-08 eV |

Parameter counts match the protocol. Each summary's `final_dev_mae_eV` matches its last log line and the pass-60 value
in `analyze.json`. The prediction check recomputes the mean absolute error of each saved prediction file against
`dev_targets.npy` and compares it with the logged `dev_mae_eV`.

- Data: `data_ready` events (launch check) show train 100,000 and dev 50,000 in both workers, with both dataset
  manifests matching the pinned values. `dev_source_idx.npy` is 50,000 rows, contiguous, range 500,000-549,999, SHA-256
  `1e76052787e7de525c993ca40675c067e790079ea3df5cfc2312e77988998838` (the same hash as the PPGN/SSWL 500K closure).
  `dev_targets.npy` is finite (targets SHA-256 starts `fc080fdb545a12ae`, equal to that closure's).
- Seed: seed 42, one run per arm (protocol; `run.py`).
- Hold arms: log passes 1-40 equal the base arm's exactly; passes 41-60 have `lr_multiplier` fixed at 0.28305813044122097
  (the base arm's pass-40 value; the base arm's pass 41 is 0.25814). Base arms keep `snapshot_pass40.pt`.
- Protected roles: no tail, official valid or test file was read, opened or counted. Only development rows were used.
  `analyze.py` read the slice membership file and checked it against its frozen SHA-256.

## Cost record

`closure_inputs/hardmol_costs.json` holds one event: `wall_hours` measured 1.0512264536408333 (last `_kernel_log.json`
time, 3,784.415 s, which covers the whole T4x2 session including data load). `device_hours`, `cpu_hours` and
`queue_hours` are `measurement_missing` (null): device hours are not doubled and queue time was not recorded.
The planned event `costs/cost-hardmol-100k-20261203-s42-planned.json` (1.8 h wall, estimated) is a plan, not a measure.

## Deviations and infrastructure notes

- `evidence/` holds the small files only (summaries, train logs, `analyze.json`, retrieval record, check output).
  Checkpoints, snapshots and prediction files stay in the artifact directory above. `dev_source_idx.npy` is not copied;
  the check script computes its SHA-256 from the retrieved file.
- `_kernel_log.json` shows the live-log parser phase as `init`; the arm logs were read from the files instead.
- The effect and CI fields of the closure decision are `null` (`closure_inputs/hardmol_decision.json`): the control arm
  is inside the same trajectory and no separate `CLOSED` reference record with a matching `pairs[]` exists.
- Single seed, no second init: noise is not measured here (protocol).

## Mechanical verdict

PASS. No retry, no pause, no missing arm. Science: see [decision.md](decision.md).

## Gate run on the experiment branch (before archive merge)

Command: `platforms/local/close_experiment_gate.py --experiment experiments/pcqm_hardmol_backbone_100k_20261203 --verdict STOP --branch codex/exp/hard-mol-backbone-20261203` (exit 1). Raw output:

```
[FAIL] evidence_metadata
    - train_config.json/run_spec.json/evidence/tail_eval.json (nothing to resolve)
    fix: write the experiment evidence files
[FAIL] rml_terminal
    - no finalized trajectory in trajectory_index.json for None (terminal.json missing?)
    fix: run accept_run.py --closure-input, then `rml terminal-pipeline`/`legacy-terminal` and `rml rebuild`
[PASS] git_branch_worktree
[FAIL] obsidian_vault
    - validate_vault.py: roken wikilink [[models/100k_pcqm_rank1_valence_paths_100k_20261203_J_endpoint_prod|模型卡]]
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_B0_backbone: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_F_endpoint_sq: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_J_endpoint_prod: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_S_cross_perm: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
    fix: rerun with --refresh-vault; fix the field list that validate_vault.py printed at its source (evidence files), never in the card
[PASS] navigation_budget
CLOSURE GATE FAILED
```

Reading of the three failed checks. No file was forged to make them pass.

- `evidence_metadata` and `rml_terminal`: this experiment ran in the direct-push Kaggle layout. That layout writes no
  `train_config.json` or `run_spec.json`, so the gate has nothing to resolve. This is structural, not a data problem.
  The RML closure exists (`closure_hardmol/`, `rml_finalized/`, derived indexes rebuilt, `check --frozen` passes).
- `obsidian_vault`: `validate_vault.py` fails on reciprocal links of the Rank 1 valence-paths model cards
  (`rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42`). Those cards belong to another experiment and are not
  touched by this closure. The vault was not refreshed (`--refresh-vault` not used).

## Gate run after archive merge

The archive branch is slim: it has no `platforms/local/close_experiment_gate.py` and no `research_memory/derived/`, so the gate cannot run inside it (first attempt exit 2, then exit 1 with `--repo-root` set to the archive checkout: FileNotFoundError on `research_memory/derived/trajectory_index.json`). The gate was therefore run from the experiment worktree with `--require-archived` (exit 1). The experiment worktree was still present, which explains the `git_branch_worktree` fail; the other three fails match the first run. Raw output:

```
[FAIL] evidence_metadata
    - train_config.json/run_spec.json/evidence/tail_eval.json (nothing to resolve)
    fix: write the experiment evidence files
[FAIL] rml_terminal
    - no finalized trajectory in trajectory_index.json for None (terminal.json missing?)
    fix: run accept_run.py --closure-input, then `rml terminal-pipeline`/`legacy-terminal` and `rml rebuild`
[FAIL] git_branch_worktree
    - a worktree still checks out codex/exp/hard-mol-backbone-20261203
    fix: commit, merge to molgap-desktop (KEEP) or archive (STOP), update CURRENT_STATE.md, `git worktree remove` the experiment worktree
[FAIL] obsidian_vault
    - validate_vault.py: roken wikilink [[models/100k_pcqm_rank1_valence_paths_100k_20261203_J_endpoint_prod|模型卡]]
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_B0_backbone: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_F_endpoint_sq: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_J_endpoint_prod: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
  - models/100k_pcqm_rank1_valence_paths_100k_20261203_S_cross_perm: missing reciprocal link with rml_evidence/T-pcqm-r1-valpath-t4x2-100k-20261203-s42
    fix: rerun with --refresh-vault; fix the field list that validate_vault.py printed at its source (evidence files), never in the card
[PASS] navigation_budget
CLOSURE GATE FAILED
```
