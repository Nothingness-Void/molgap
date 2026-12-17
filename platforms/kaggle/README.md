# Kaggle Adapter

Kaggle is the server-side queue: submit through `pair.py` (or `cli submit`), check the remote state, never start a local slot-trigger process. One route serves every model script; the procedure is in the [skill](../../skills/kaggle-molgap-workloads/SKILL.md).

## Commands (all read-only except `pair.py push` and `upload-dataset`; each has `--help`)

| Command | Does |
|---|---|
| `pair.py plan / push / status / retrieve / close / upload-dataset` | any two experiment scripts on one dual-T4 kernel; `plan` needs no network |
| `kernel_download.py` | status or download of any kernel's latest version, several in parallel, `--summarize` |
| `check_quota.py --json` | per-account GPU quota and reset time |
| `check_logs.py --json` | live log stream while a kernel runs: `TRAIN_LOG` passes, dev/train MAE, ETA (the text table adds paired deltas); a pair kernel needs `owner/slug` |
| `dashboard.py live --open`, `open_kaggle_dashboard.bat` | local live dashboard ([server dashboard](dashboard/README.md)) |
| `../local/resources.py` | one JSON across platforms, alerts first; `route` rejects platforms that cannot hold a job |

Do not hand-poll `kaggle.exe` or write scratch status scripts. A queue response or a successful push is not training acceptance.

## What the code enforces before a push

- Clean committed checkout only; the packaged source is exactly what runs.
- Credentials come from the machine profile by the pair's `owner`; a key with another username is rejected.
- Quota at least the run's wall cap (default 11 h; `--min-quota-hours 0` skips). A live version of the same pair blocks a new push.
- Every imported module and `{source}` path is packed or listed in `pip_packages`; the isolated import check uses the image package list before upload.
- The push intent is written just before the POST. A timeout or lost response is `PUSH_STATE_UNKNOWN`, also for an earlier commit: read `status`, never push again blind.
- Exit 2 pauses a lane. Check remote status before resuming. A live version blocks another push. The lane's `resume` key restores `last_checkpoint.pt` and `train_log.jsonl` per stage by default and skips completed stages.
- Retrieve while the pushed version is still the latest on Kaggle. Review `_summary.json` and the version pin before closing.

## Accounts

| Account label | Kaggle owner | Accepted fixed PCQM 100K/500K evidence |
| --- | --- | --- |
| Kaggle1 | `nothingnessvoid` | `platforms/_records/kaggle/pcqm_fixed_datasets_v1/` |
| Kaggle2 | `kaseichou` | `platforms/_records/kaggle/pcqm_fixed_datasets_kaggle2_v1/` |
| Kaggle3 | `nvoid912` | `platforms/_records/kaggle/pcqm_fixed_datasets_kaggle3_v1/` |

All three hold the accepted, byte-identical private OGB PCQM4Mv2 100K and SCNet-matched 500K graph datasets; the records own the exact
references and hashes. Kaggle1 and Kaggle2 may not hold the 1M and full identities. These mirrors give no access to protected evaluation roles.
Kaggle3 also holds the source layer `nvoid912/molgap-v5-desktop-runtime` (evidence: `platforms/_records/kaggle/molgap_v5_desktop_runtime_kaggle3_v1/`).
Its batch API did not allocate TPU v5e-8 despite correct metadata; TPU stays gated by an interactive hardware and framework preflight.

## Frozen route

For gptrans_t/2 only, enable `archive/gptrans_t2` in this PowerShell session with `$env:MOLGAP_GPTRANS_T2='1'`.
The existing submit and retrieval script paths then work. Disable with `Remove-Item Env:MOLGAP_GPTRANS_T2`. Historical evidence stays in `platforms/_records/kaggle/`.
