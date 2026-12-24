# Colab Adapter

This directory contains durable Colab launch bundles, currently centered on
repaired-2M 3D graph construction. Notebooks are platform adapters; reusable
graph and acceptance logic remains in `src/molgap/`.

Live status is
owned by `CURRENT_STATE.md`; downloaded evidence belongs in
`platforms/_records/`.

## Credentials and Agents

Account tokens live in the Windows credential store and in the plugin's own data folder `~/.colab-monitor`; nothing is kept in the repo.
`adapter.py` starts the colab-monitor plugin from the main checkout (`.agents/plugins/colab-monitor/server/.venv`). From a separate worktree or a
Chinese path it finds the main checkout itself (`git rev-parse --git-common-dir`, read as UTF-8) and restores every account from the credential store.
Claude Code, Codex and any other agent therefore need no Antigravity plugin, no environment variable and no new login:
`platforms/local/resources.py` lists every connected account with its CU balance and running runtimes (read-only).

## Long Jobs

A job is `experiments/<q>/colab_job.json`; `adapter.py --help` lists its keys, the reply states and the billing rules. Without it, `--execute` and `status --remote`
are BLOCKED. One `--arm` per call. `<job>` below stands for `--experiment experiments/<q> --repo-root . --arm <member>`.
Unattended runs use `platforms/watch.py`; the verbs below are what it calls.

```
python platforms/colab/adapter.py submit <job>                          # dry run: gpus, inputs, entry, nothing starts
python platforms/colab/adapter.py submit <job> --execute [--gpu L4] [--account ID] [--resume | --resume-from DIR]
python platforms/colab/adapter.py status <job> --remote
python platforms/colab/adapter.py retrieve <job> --destination DIR --execute [--keep-running]
python platforms/colab/adapter.py stop <job> --execute                  # stop the runtime and end the billing
```

## Read-Only Checks

These never start a runtime or spend compute: `cli whoami`, `cli status` (without `--remote` reads local receipts only; with
`--remote` syncs local session state and reads markers and compute-unit balance without starting a runtime), and `cli submit`
without `--execute` (dry run; finished experiments are refused). `rml doctor` only reads `completeness_report.json`; it writes
nothing unless `--clean-staging --apply` is given.
