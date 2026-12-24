# Platforms

How a run reaches a compute environment. These directories adapt package
behavior to a platform; they do not define model logic and do not declare live
job status.

New local preparation starts with the
[infrastructure quickstart](../docs/operations/EXPERIMENT_QUICKSTART.md).
`local/run.py` selects the checkout with the shared dependency interpreter;
machine profiles keep new data, run artifacts and scratch outside the repository.

For platform migration, connection-independent resume and bootstrap rules, read
[REMOTE_HANDOFF](REMOTE_HANDOFF.md).
For desktop/server roles and what each branch may take, read [BRANCHES](../BRANCHES.md).

To add a platform (one directory, `platform.json` descriptor, no shared-code edits) read [ADD_A_PLATFORM](ADD_A_PLATFORM.md).

| Platform | Path | Role |
|---|---|---|
| Local | `local/` | Selected-checkout launcher, local submission, scheduler and resource summary |
| Kaggle | `kaggle/` | Read-only monitors (`check_quota.py`, `check_logs.py`, `dashboard.py`, `open_kaggle_dashboard.bat`), `pair.py` (any two experiments on one dual-T4 kernel) |
| Modal | `modal/` | One arm on one paid GPU per job, resumable; `python platforms/modal/adapter.py --help` |
| Colab | `colab/` | Resumable GPU jobs from `colab_job.json`, run unattended by `watch.py`; see the [skill](../skills/colab-molgap-workloads/SKILL.md) |
| IMS | `ims/` | Read-only monitor (`check_queue.py`, `open_ims_dashboard.bat`), shared-cluster CPU/NVIDIA A100 queue adapters, bounded arrays, staged handoffs |
| — | `_records/` | Retrieved outputs, staging payloads, acceptance records |

Run `.venv\Scripts\python.exe platforms/local/resources.py` once from the checkout for installed monitors. Read the JSON even on exit 3. Each alert names its target, such as a job ID for `job_failed` or a kernel for `push_unconfirmed`. The same report includes the state of every default source. IMS requires `--ims` after [REMOTE_HANDOFF](REMOTE_HANDOFF.md). For scheduling, append `route --hours H` to check platform limits. Each platform owns its [limits and probes](ADD_A_PLATFORM.md#resource-monitors-and-accounts).

Before leaving runs unattended, start `wake` of `platforms/local/local_sched.py` in the background (a second session: its own `--state`); it exits, saying why, when a local job ends or waits long, the card sits idle, the scheduler is dead or a `watch.py` run ends or loses its watcher (`wake --help`). For a `watch.py` run's alerts during the run, use `watch.py wait`.

The complete 2026-08-25 IMS experiment-record snapshot and its remote/local
SHA-256 verification are indexed in `_records/ims/README.md`.

Two placement rules keep this from re-accumulating:

- A package used by **one** experiment lives with that experiment
  (`experiments/<name>/kaggle*/`). Only cross-experiment adapters live here.
- `_records/` is retrieved evidence, not code. Nothing imports from it.
