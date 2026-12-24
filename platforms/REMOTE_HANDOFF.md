# Remote Work Handoff

Entry point for remote MolGap work. No credentials here: connection details live in the user's local
inventory outside Git. Live status comes from the scheduler and [CURRENT_STATE](../CURRENT_STATE.md),
never from this page.

## Before connecting or submitting

Read [AGENTS.md](../AGENTS.md), `CURRENT_STATE.md` and the experiment's decision or status file. Inspect
the scheduler and logs first: a quiet or pending job is not failed, and nothing is relaunched blind.

## Resume contract (all platforms)

Identify dataset, job state, inputs, output directory, seed and code revision; validate partial state
(checksums, rows, finite targets, next shard or epoch); resume from an explicit accepted checkpoint or
manifest, never from stray worker files. Keep atomic `best`/`last` checkpoints, SHA-256 manifests and
one output directory per identity; never overwrite accepted data. Scheduler success or `COMPLETE` is
not acceptance. Build graphs on CPU; use GPU only after the cache passes acceptance.

## Molecular Research Server (IMS/RCCS)

Use the [ims-molgap-workloads skill](../skills/ims-molgap-workloads/SKILL.md) and `platforms/ims/`.
The accelerator is **NVIDIA A100**; never call this queue a generic GPU, V100, T4 or H100.

### Safety boundary

The only server directory the user owns and authorizes access to is:

`/lustre/home/users/sm2/chou`

Do not list, search, stat, read, copy, write, move, or otherwise probe any path
outside that directory tree. This prohibition applies even to read-only
diagnostics and paths that appear technically accessible. Resolve every
destination with `realpath` before a write, move, or deletion and verify that
it remains below the authorized root. Never modify other users, system
packages, services, queues, or host configuration. Sustained work must go
through the scheduler, not the login node. Recursive deletion requires
explicit user approval and resolved-path proof.

### Scheduler and local read-only monitor

```powershell
.\.venv\Scripts\python.exe -S platforms/ims/check_queue.py --json   # --web --open for the UI
```

Raw commands for interactive work: `jobinfo -c|-m|-w|-s`, `showlim -c|-d`, `jsub -q H job.pbs`,
`jdel JOB_ID` (only after diagnosing a failed or stale job). An empty `jobinfo -c` invalidates nothing.

## Kaggle and Colab

Follow the [Kaggle](../skills/kaggle-molgap-workloads/SKILL.md) and
[Colab](../skills/colab-molgap-workloads/SKILL.md) skills. Kaggle owns its queue: submit through the
unified route, never push by hand or run local trigger loops. Resume by mounting the prior output as a
private dataset. Never expose tokens.

## Before any new submission

Confirm the newest user request, no duplicate run identity, and verified inputs; record the job ID or
kernel slug, code identity, input hashes, output location and recovery command. Sealed evaluation
labels and the production registry need the user's explicit authorization.
