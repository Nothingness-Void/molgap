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

## Long job: one member per call

The job is `experiments/<q>/colab_job.json`; `adapter.py --help` lists every key and reply state. Unattended runs go through
`platforms/watch.py` (`--help`); never write a per-experiment watcher, account picker or bundle script.

```powershell
$job = "--experiment", "experiments/<q>", "--repo-root", ".", "--arm", "<member>"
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
- Only a clean committed tree is submitted with `--execute`. A paid GPU run needs the user's go-ahead as in `AGENTS.md`.
- Closing a retrieved run follows the Kaggle skill's "Close a retrieved run".

See `platforms/colab/README.md` for the paid-accelerator gate and read-only checks.
