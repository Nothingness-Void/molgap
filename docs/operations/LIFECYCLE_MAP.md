# Lifecycle map

Verified by: tests/test_documentation_navigation.py::test_lifecycle_map_commands_exist

The path people use: look up, write a short protocol, submit, watch, retrieve, decide, file.
The rules and limits are in [AGENTS.md](../../AGENTS.md); this page owns the command order.
Every script explains its flags with `--help`. A command change must change its row here.

`rml` means `platforms/local/run.py --module molgap.research_memory -- --repo-root .`;
`cli` means `platforms/local/run.py -- ` (runs `molgap.experiment_cli`).

## The path

1. **Look up** (`rml lookup`), then write `experiments/<q>/protocol.md` and commit it with the code.
2. **Local GPU:** `platforms/local/local_sched.py submit --label X --gpu -- <command>`; `status`,
   `wait ID`, `log ID`. A busy card queues the job.
3. **Kaggle:** `platforms/kaggle/pair.py` `plan`, `push --execute`, `status --remote`, `retrieve`,
   `close` ([skill](../../skills/kaggle-molgap-workloads/SKILL.md)).
4. **Colab or Modal, unattended:** `platforms/watch.py run --execute`, then `wait` or `show`
   ([Colab](../../skills/colab-molgap-workloads/SKILL.md), [Modal](../../skills/modal-molgap-workloads/SKILL.md)).
5. **IMS:** the [skill](../../skills/ims-molgap-workloads/SKILL.md), after
   [REMOTE_HANDOFF](../../platforms/REMOTE_HANDOFF.md).
6. **Decide:** score, write `decision.md`. File in batches: `cli reindex` for the experiment index,
   `cli close` for experiments with a `trajectory.json`, then merge and remove the worktree
   ([branches](../../BRANCHES.md)).

`cli submit` is the other front door for an experiment that has an `experiment.json`
([quickstart](EXPERIMENT_QUICKSTART.md)).

## Commands

Who: M = machine, H = a person or reviewing agent decides.

| Stage | Command | Who | Reads | Writes |
|---|---|---|---|---|
| Research | `rml lookup`, `rml cards` | M | derived indexes | stdout: prior work |
| Research | `rml levers --family F`, `rml gaps` | M | derived indexes | stdout: tested levers, noise, gaps |
| Research | `cli catalog` | M | addon catalog | stdout: usable addons |
| Plan | `cli freeze-input`, `cli check-workflow` | M | committed `experiment.json` | frozen inputs; blockers |
| Observe | `platforms/local/resources.py` (各平台状态: what runs everywhere and what needs attention; exit 3 means alerts) | M | local receipts | stdout |
| Observe | `cli whoami`, `cli status` (`--remote` for remote state) | M | machine profile, receipts | stdout |
| Propose | `platforms/local/local_sched.py submit --label X --gpu` | M | command after `--` | queued job |
| Propose | `platforms/kaggle/pair.py push --execute` | M | pair file, lane files | staged bundle, `push_intent.json`, kernel version |
| Propose | `platforms/watch.py run --experiment experiments/<q> --repo-root . --arm A --execute` | M | `experiment.json`, job file | watch state and pulls under the artifact root |
| Propose | `cli submit [--resume]` (dry run unless `--execute`; calls `platforms/<name>/adapter.py`; IMS uses `platforms/ims/v4_submit/submit_from_windows.py`) | M | committed `experiments/<q>/experiment.json` | submit file or submission. A lost Kaggle push response is `PUSH_STATE_UNKNOWN`: read `pair.py status`, never push blind |
| Observe | `platforms/kaggle/check_quota.py`, `platforms/kaggle/check_logs.py`, `platforms/kaggle/dashboard.py live` ([full snapshot](../../platforms/kaggle/dashboard/README.md)) | M | accounts, kernels | stdout |
| Observe | `platforms/ims/check_queue.py --collect` with optional `--web --snapshot` ([dashboard](../../platforms/ims/dashboard/README.md)) | M | scheduler | snapshot |
| Retrieve | `cli retrieve --destination <dir>` (`--execute` to copy; refuses protected roles), or `pair.py retrieve` | M | remote outputs | retrieved files, `_summary.json` or `evidence_pack.json` |
| Accept | `rml analyze` | M | saved predictions | post-hoc numbers |
| Accept | `platforms/local/accept_run.py` (`--diagnose`, `--closure-input`), `cli draft-closure` (run-keyed runs) | M | retrieved files | diagnosis, closure draft, terminal records |
| Accept | `platforms/kaggle/pair.py close` (IMS: `platforms/ims/close.py`) | H | your judgement file | RML closure package; prints the `cli close` command |
| Archive | `rml check --frozen` (`--portable` lists missing artifacts) | M | RML records | pass or fail |
| Archive | `cli close --experiment experiments/<q> --verdict KEEP\|STOP\|INCONCLUSIVE` (`--execute` registers; adding `--push` afterwards merges or archives, removes the worktree and pushes, only with the user's yes; INCONCLUSIVE needs `--route archive`) | M | terminal arms, final weight, RML inputs | RML terminal, index, local commit; merge and push only with `--push` |
| Archive | `platforms/local/close_experiment_gate.py --experiment experiments/<q>` (full-scale run or recommended-model change only) | M | evidence, RML, git | per-gate PASS/FAIL, storage reclaim |
| Archive | `cli reindex` (`--execute`), `cli import-closure`, `rml doctor`, `rml terminal-rebuild --trajectory PATH` | M | entry files, branch, trajectory | index lines, imported evidence, derived RML repair |

## What a person decides

1. **Question and decision line**, written in `protocol.md` before the first result. Read noise from
   `rml levers`; do not copy a gate from an older run.
2. **Review of new training code:** one pass over the diff. The frozen Kaggle route also reads
   `pre_submit_review.json`.
3. **Outcome and reason** in `decision.md`; never edit a decision after closing it.
4. **Role states:** give `--protected-role-use` only from observed facts.
5. **Push:** only on the user's word.

## Obsidian vault

A read-only view at `D:/molgap-artifacts/molgap-vault`, never an authority or prior-evidence source
([skill](../../skills/molgap-obsidian-vault/SKILL.md)). Closure refreshes it; a vault failure never
blocks closure. Write only in its hand-written zones. `MOLGAP_VAULT_AUTOREFRESH=0` skips the refresh.

## Not in this table

`rml rebuild` (only after a standalone canonical edit; closure already rebuilds), `cli prepare-resume`
and the paused frozen route ([CLI](EXPERIMENT_CLI.md)).

Other `rml` commands (rare or called by the commands above): `validate`, `status`, `package-ready`, `backtest-screening`, `plan`, `finalize`, `terminal-pipeline`, `legacy-terminal`, `recover-trace`, `replay-pool`, `backtest-policy`.
Other `cli` commands (called by the workflow scripts; see the [CLI reference](EXPERIMENT_CLI.md)): `locate-run`, `draft-role-audit`, `diagnose`, `validate-spec`, `package`, `preflight`, `launch-receipt`, `terminal`, `plan-prospective`, `check-release`, `check-acceptance`, `inspect-output`, `accept-terminal`, `prepare-workflow`, `prepare-family-training`, `accept-workflow`, `build-terminal`, `prepare-release`, `check-preparation`, `workflow-info`, `build-resume`, `source-dependencies`.
