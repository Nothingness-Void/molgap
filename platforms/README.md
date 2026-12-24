# Platforms

How a run reaches a compute environment. These directories adapt package
behavior to a platform; they do not define model logic and do not declare live
job status.

New local preparation starts with the
[infrastructure quickstart](../docs/operations/EXPERIMENT_QUICKSTART.md).
`local/run.py` selects the checkout with the shared dependency interpreter;
machine profiles keep new data, run artifacts and scratch outside the repository.

For explicitly authorized same-owner platform migration, connection-independent
resume and bootstrap rules, read [REMOTE_HANDOFF](REMOTE_HANDOFF.md).
This does not authorize automatic desktop/server job takeover.
For the shared immutable-source, run-spec, runtime-certificate, and submission
workflow used by V4 screens, read `V4_EXECUTION_CONTRACT.md`.
For the stable V5 machine topology, desktop offline behavior, and evidence
handoff boundary, read the [V5 common contract](../docs/operations/MOLGAP_COMMON_DIRECTION_V5_FINAL.md)
and [desktop handoff](../docs/operations/DESKTOP_AGENT_HANDOFF_V5_FINAL.md).

To add a platform (one directory, `platform.json` descriptor, no shared-code edits) read [ADD_A_PLATFORM](ADD_A_PLATFORM.md).

| Platform | Path | Role |
|---|---|---|
| Local | `local/` | Selected-checkout launcher, local submission, scheduler and resource summary |
| Kaggle | `kaggle/` | Read-only monitors (`check_quota.py`, `check_logs.py`, `dashboard.py`, `open_kaggle_dashboard.bat`), `pair.py` (any two experiments on one dual-T4 kernel) |
| Modal | `modal/` | One arm on one paid GPU per job, resumable; `python platforms/modal/adapter.py --help` |
| SCNet | `scnet/` | Slurm job files, DCU environment checks, storage migration |
| Colab | `colab/` | Resumable GPU jobs from `colab_job.json`, run unattended by `watch.py`; see the [skill](../skills/colab-molgap-workloads/SKILL.md) |
| IMS | `ims/` | Read-only monitor (`check_queue.py`, `open_ims_dashboard.bat`), shared-cluster CPU/NVIDIA A100 queue adapters, bounded arrays, staged handoffs |
| — | `_records/` | Retrieved outputs, staging payloads, acceptance records |

Run `.venv\Scripts\python.exe platforms/local/resources.py` once from the checkout for installed monitors. Read the JSON even on exit 3. Each alert names its target, such as a job ID for `job_failed` or a kernel for `push_unconfirmed`. The same report includes the state of every default source. IMS requires `--ims` after [REMOTE_HANDOFF](REMOTE_HANDOFF.md). For scheduling, append `route --hours H` to check platform limits. Each platform owns its [limits and probes](ADD_A_PLATFORM.md#resource-monitors-and-accounts).

The complete 2026-08-25 IMS experiment-record snapshot and its remote/local
SHA-256 verification are indexed in `_records/ims/README.md`.

Two placement rules keep this from re-accumulating:

- A package used by **one** experiment lives with that experiment
  (`experiments/<name>/kaggle*/`). Only cross-experiment adapters live here.
- `_records/` is retrieved evidence, not code. Nothing imports from it.

## Durability Contract

Every remote job must:

1. Write progress and manifests atomically.
2. Emit independently retrievable bounded chunks.
3. Accept explicit resume inputs.
4. Validate identifiers, labels, counts, and checksums after retrieval.
5. Keep the worker filesystem from becoming the sole asset copy.

Live workload state is in `CURRENT_STATE.md`. Retrieved payloads and acceptance
records are under `_records/`.

## Resource Separation

Remote workloads use two independently resumable stages:

1. **High-memory CPU**: CSV parsing, identity reconciliation, ETKDG/MMFF,
   2D/3D graph construction, sharding, and strict graph acceptance.
2. **GPU/DCU**: encoder training, checkpoint continuation, embedding export,
   and fusion/head training.

Do not allocate a GPU/DCU while CPU graph construction is running. The CPU
stage must publish immutable bounded graph parts plus counts, source-index
alignment, finite-label checks, and SHA256 manifests before a GPU/DCU training
job is submitted. Training jobs consume the accepted graph version rather than
rebuilding graphs in worker-local storage.

An exception requires measured evidence that graph generation itself uses a
GPU implementation and reduces total billed compute. Merely running RDKit
ETKDG inside a GPU runtime is not an exception.
