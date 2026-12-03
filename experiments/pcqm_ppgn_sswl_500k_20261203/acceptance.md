# Mechanical acceptance (no science here)

Two direct-push Kaggle kernels, one T4x2 session each, version 1, status COMPLETE (read-only `check_logs.py`
with explicit slugs). Rules and thresholds: [protocol.md](protocol.md). Numbers: [evidence/](evidence/).

## Retrieval

| Item | a (PPGN) | b (SSWL) |
|---|---|---|
| Kernel | `nvoid912/molgap-ppgn-sswl-500k-1203-a` (kaggle3), id 149137118 | `kaseichou/molgap-ppgn-sswl-500k-1203-b` (kaggle2), id 149137138 |
| Retrieved to | `D:/molgap-artifacts/ppgn-sswl-500k-20261203/retrieved-a/` | `.../retrieved-b/` |
| Files | 152, per-file SHA-256 in [retrieval_a.json](evidence/retrieval_a.json) | 152, [retrieval_b.json](evidence/retrieval_b.json) |
| `kernel.py` SHA-256 (build receipt = file in `build/` and `build2/`) | `e23bad74...2880634` | `32eed9a7...3913d2d` |
| `PAUSED.json` | none: all three arm chains finished | none |
| Session wall (last log time) | 23,655.4 s = 6.571 h | 12,103.3 s = 3.362 h |

Both directories are new and were not overwritten. Measured: wall hours. Missing: device hours (not doubled).
The latest-version output was downloaded; the push receipts name version 1 and no later version was pushed.

## Checks (script: [check_acceptance.py](evidence/check_acceptance.py), output: [acceptance_check.txt](evidence/acceptance_check.txt))

| Arm | Params | Log passes (1..60) | Train rows | Finite (log, preds) | Pred files | Max abs(pred MAE - logged dev MAE) |
|---|---:|---|---:|---|---:|---|
| `ppgn_matmul` | 2,252,033 | 60 | 500,000 | yes | 60 | 4.5e-08 eV |
| `ppgn_separable` | 2,252,033 | 60 | 500,000 | yes | 60 | 4.5e-08 eV |
| `ppgn_matmul_hold` | 2,252,033 | 60 (1-40 copied from base) | 500,000 | yes | 20 (41-60) | 3.0e-08 eV |
| `sswl_dual` | 2,063,022 | 60 | 500,000 | yes | 60 | 3.0e-08 eV |
| `sswl_single` | 2,063,094 | 60 | 500,000 | yes | 60 | 3.0e-08 eV |
| `sswl_dual_hold` | 2,063,022 | 60 (1-40 copied from base) | 500,000 | yes | 20 (41-60) | 2.2e-08 eV |

Parameter counts match the protocol. Each summary matches its last log line. Evaluation in `run.py` uses the EMA
model (`evaluate(ema, dev, center)`), so M(k) is the EMA dev MAE.

- Data: `data_ready` events in both logs show train 500,000 and dev 50,000. `dev_source_idx.npy` is 50,000 rows,
  range 500,000-549,999, SHA-256 `1e76052787e7de525c993ca40675c067e790079ea3df5cfc2312e77988998838`
  (equals the development row-manifest hash of the 100K PPGN closure). `dev_targets.npy` is finite and equal in a and b
  (same indices and targets byte for byte; targets SHA-256 starts `fc080fdb545a12ae`).
- Seed: `SEED = 42` in `run.py`, `PYTHONHASHSEED=42`, same `run.py` for both kernels.
- Hold arms: log passes 1-40 equal the base arm's exactly; passes 41-60 have `lr_multiplier` fixed at 0.28305813044122097
  (the base arm's pass-40 value; the base arm's pass 41 is 0.25814). Base arms keep `snapshot_pass40.pt`
  (PPGN `b1be991c...`, SSWL `0b5107bf...`); the hold arms share the base's pass-1-40 log and branch from it.
- Protected roles: no tail, official valid or test file was read, opened or counted. Only development rows were used.

## Deviations and infrastructure notes

- `kaggle kernels output` returned HTTP 403 for both accounts, and this worktree's `retrieve_family_outputs.py` has
  no `--kernel` flag (the primary checkout's copy has it; this worktree predates it). Retrieval therefore used a
  small script that calls the same `kernels/output` endpoint as `check_logs.py`: [retrieve_outputs.py](evidence/retrieve_outputs.py).
  The API gave no remote sizes, so only local SHA-256 and byte counts are recorded.
- `check_logs.py` shows both kernels as phase `init` with no arms: its parser does not know these direct-push logs.
- The build receipts name source commit `2930e11ac`; both trajectories name `ab8d1b5b8`. Both exist on the branch.
- Single seed, no second init: noise is not measured here (protocol).

## Mechanical verdict

PASS for both kernels. No retry, no pause, no missing arm. Science: see [decision.md](decision.md).
