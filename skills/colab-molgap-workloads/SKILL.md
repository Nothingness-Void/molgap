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

The job is `experiments/<q>/colab_job.json` (`molgap-colab-job-spec-v1`). The module docstring of `platforms/colab/adapter.py` and `--help` list every key.

```powershell
$job = "--experiment", "experiments/<q>", "--repo-root", ".", "--arm", "<member>"
& $python platforms/colab/adapter.py submit $job --detach                    # dry run; read gpu, inputs and entry first
& $python platforms/colab/adapter.py submit $job --detach --execute [--gpu A100] [--account ID] [--session NAME] [--input NAME=PATH] [--resume-from DIR]
& $python platforms/colab/adapter.py status $job --remote
& $python platforms/colab/adapter.py retrieve $job --destination $out --execute [--keep-running | --wait HOURS]
& $python platforms/colab/adapter.py stop $job --execute
```

- The runtime bills CU while it exists. A finished or failed job is stopped only by `retrieve` or `stop`: never leave one unpolled. `retrieve --wait HOURS` polls every 5
  minutes, then pulls and stops.
- A paused job (`PAUSED.json`, exit 2) keeps its runtime. Continue on the same VM with `submit $job --detach --resume --execute` (account from the receipt), or give `--resume-from` an earlier pull holding every `resume_files` entry to start on a new VM.
- `retrieve` never stops a COMPLETE job whose declared `outputs` are missing on the VM: it reports BLOCKED and leaves the runtime for you to inspect.
- `--gpu` must be allowed by the job file; the account must hold at least `budget_cu.per_member_cap`. Blank account picks the idle one with the most CU.
- Receipts are keyed by session, so two members never share one. Dry runs (no `--execute`) never start a runtime.

## Rules that stop real losses

- Fixed PCQM 100K/500K datasets are read-only on Colab: mount them, never rebuild. Tail-holdout rows and official valid/test data never go to Colab.
- The job file needs `outputs`; a missing output list, an unfilled `<placeholder>` or a bad remote path is refused before any upload.
- Only a clean committed tree is submitted with `--execute`. A paid GPU run needs the user's go-ahead as in `AGENTS.md`.
- Closing a retrieved run follows the Kaggle skill's "Close a retrieved run".

See `platforms/colab/README.md` for the paid-accelerator gate and read-only checks.
