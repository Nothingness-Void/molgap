---
name: colab-molgap-workloads
description: Submit, monitor, retrieve and stop long MolGap jobs on Google Colab through platforms/colab/adapter.py, with accounts read from the machine's credential store.
---

# Colab MolGap

`$python` is `D:/文档/molgap/.venv/Scripts/python.exe`. Run from the main checkout or any worktree.

## Accounts: nothing to install

Tokens sit in the Windows credential store and `~/.colab-monitor`. `adapter.py` starts the main checkout's colab-monitor plugin by itself (also from a worktree or a
Chinese path) and restores every account. No Antigravity plugin, no environment variable, no new login, for any agent. Keys are never printed.

```powershell
& $python platforms/local/resources.py        # alerts first; every Colab account, its CU balance and running runtimes (read-only)
```

## Run a job: write one file, start one command

1. Copy `experiments/infra_colab_smoke_20261224/`: `experiment.json`, `colab_job.json` (keys: `adapter.py --help`) and an entry script that
   writes its checkpoint and `PAUSED.json` / `completion.json` like `train.py`. Set your own `session`, `remote_root` and `cu_cap`. Commit.
   `cu_cap` (compute units) covers all runtimes of the member; at the cap the run is pulled and given up. Count 3 CU/h for an L4, 1.9 for
   a T4, 6.8 for an A100 (upper bounds) and add 30%. The dry run prints `hours_within_cap`.
2. Dry run, then start the watcher as a local CPU job. It submits, waits for a card, pulls, resumes and stops:

```powershell
$job = "--experiment", "experiments/<q>", "--repo-root", ".", "--arm", "<member>"
& $python platforms/watch.py run $job                                        # dry run
& $python platforms/local/local_sched.py submit --label <q>-<member> --cpus 1 --est-min 600 --cwd (Get-Location).Path -- $python platforms/watch.py run $job --execute
& $python platforms/watch.py wait                                            # run in the background: returns on an alert or the end
& $python platforms/watch.py show                                            # every watched run, now
```

PowerShell syntax; in Bash write the flags out. The computer must stay awake: while it sleeps nobody polls and the runtime keeps billing.
Limits, alerts and retry rules: `platforms/watch.py --help`.
Start members one after another (`--after <job id>`, or wait for the first card): two submits at once may pick the same account.
Results: `D:/molgap-artifacts/watch/pull/<q>.<member>/`. Never write a per-experiment watcher, account picker or bundle script.

## Single steps by hand

```powershell
& $python platforms/colab/adapter.py submit $job                             # dry run; read gpus, inputs and entry first
& $python platforms/colab/adapter.py submit $job --execute [--gpu L4] [--account ID] [--resume | --resume-from DIR]
& $python platforms/colab/adapter.py status $job --remote
& $python platforms/colab/adapter.py retrieve $job --destination $out --execute [--keep-running]
& $python platforms/colab/adapter.py stop $job --execute
```

- The runtime bills CU while it exists. A finished job is stopped only by `retrieve` (without `--keep-running`) or `stop`.
- A paused job (`PAUSED.json`, exit 2) continues on the same VM with `submit $job --resume --execute`, or on a new one with `--resume-from <pull>`.
- A failed start keeps the runtime and STILL BILLS: submit again to reuse it (stopped at the 3rd failure in a row), or `stop`.
- `retrieve` never stops a COMPLETE job whose declared `outputs` are missing on the VM: it reports BLOCKED and leaves the runtime for you to inspect.

## Rules that stop real losses

- Fixed PCQM 100K/500K datasets are read-only on Colab: mount them, never rebuild. Tail-holdout rows and official valid/test data never go to Colab.
- The job file needs `outputs`; a missing output list, an unfilled `<placeholder>` or a bad remote path is refused before any upload.
- Only a clean committed tree is submitted with `--execute` (the dry run does not check this). A paid run needs the user's go-ahead.
- Closing a retrieved run follows the Kaggle skill's "Close a retrieved run".

See `platforms/colab/README.md` for the paid-accelerator gate and read-only checks.
