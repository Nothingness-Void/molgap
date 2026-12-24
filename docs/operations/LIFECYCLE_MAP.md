# Lifecycle map

Verified by: tests/test_documentation_navigation.py::test_lifecycle_map_commands_exist

Five stages: research, plan, propose, accept, archive. The archive feeds the
next round of research. This page owns the command order. Flags live in the
[CLI reference](EXPERIMENT_CLI.md); gates and attribution live in the
[research protocol](RESEARCH_PROTOCOL.md). A command change must change its row
here (the documentation navigation test above checks it; it runs in the `accept` scope of `molgap.local_testing`).

## Where to start

- **Retrieve, accept, close:** the platform skill ([Kaggle](../../skills/kaggle-molgap-workloads/SKILL.md),
  [IMS](../../skills/ims-molgap-workloads/SKILL.md)), this page, [families.md](../../research_memory/derived/families.md),
  that family's page under `research_memory/derived/families/`, then the
  [closure format](RML_INTERFACES.md#decisionfacts-molgap-closure-facts-v1).
- **Plan research:** [families.md](../../research_memory/derived/families.md), the family page
  (for example [gptrans](../../research_memory/derived/families/gptrans.md)), this page,
  the [research protocol](RESEARCH_PROTOCOL.md), then [planning with RML](RML_INTERFACES.md#planning-with-the-evidence).
- **Change infrastructure:** this page, [families.md](../../research_memory/derived/families.md),
  [execution_infra](../../research_memory/derived/families/execution_infra.md),
  the [quickstart](EXPERIMENT_QUICKSTART.md), then the [reuse map](EXPERIMENT_ADDON_GUIDE.md#pick-the-operation).

## Commands
`rml` means `platforms/local/run.py --module molgap.research_memory -- --repo-root .`;
`cli` means `platforms/local/run.py -- ` (runs `molgap.experiment_cli`).
Who: M = machine does it, H = a person (or the reviewing agent) decides.

| Stage | Command | Who | Reads | Writes | Next reader |
|---|---|---|---|---|---|
| Research | `rml lookup` | M | derived indexes, cards | stdout | the planner |
| Research | `rml cards` | M | derived indexes | stdout | the planner |
| Research | `rml levers --family F` | M | family cards | stdout (tested levers, noise) | the planner |
| Research | `rml gaps` | M | derived indexes | stdout (untested ground) | the planner |
| Research | `cli catalog` | M | addon catalog | stdout (usable addons) | the planner |
| Plan | `cli freeze-input` | M | committed `experiment.json`, `protocol.md`, `decision.md` | frozen inputs under the artifact root, bound to HEAD | the submitter |
| Plan | `cli check-workflow` | M | frozen spec, RML policy | stdout (blockers) | the planner |
| Observe | `cli whoami` | M | machine profile, disk, GPU, `platforms/*/adapter.py` | stdout (1-line JSON) | the planner |
| Propose | `cli submit [--resume]` (local: queued in `local_sched`; Kaggle: pair file from `submit`; IMS: `run_spec.json`/`serial_spec.json`; Colab and Modal, unattended: `platforms/watch.py run --execute`, see the [Colab](../../skills/colab-molgap-workloads/SKILL.md) and [Modal](../../skills/modal-molgap-workloads/SKILL.md) skills) | M | committed `experiments/<q>/experiment.json` (IMS: its spec file) | dry-run submit file (`artifact`) or adapter submit (`--execute`; refuses finished experiments with `TERMINAL`; a lost Kaggle push response is `PUSH_STATE_UNKNOWN`, read with `pair.py status`) | `cli status` |
| Observe | What runs on every platform and what needs attention (各平台状态): `platforms/local/resources.py`, nothing else. One experiment: `cli status`; Colab/Modal arm to its end: `platforms/watch.py run`, then `wait`/`show` | M | local receipts (`--remote` for remote status; Colab status never starts a runtime) | stdout (folded job state); watch state and pulls under the artifact root | the watcher / the planner |
| Retrieve | `cli retrieve --destination <dir>` | M | adapter outputs (`--execute` to copy) | `evidence_pack.json` beside the retrieved files (read-only pack, refuses protected roles; a pair run retrieves with `pair.py retrieve`; `--paused` stays in the frozen `retrieve_family_outputs.py`) | verdict `KEEP` or `STOP` |
| Observe | `platforms/kaggle/check_quota.py` / `platforms/kaggle/dashboard.py live` / [collect and web with `--full-snapshot`](../../platforms/kaggle/dashboard/README.md) | M | accounts and bound kernels | stdout or read-only HTTP | the viewer |
| Propose | `platforms/kaggle/pair.py push` (backend of `cli submit` for Kaggle) | M | pair file, committed lane scripts | staged bundle, `push_intent.json`, kernel version | `pair.py retrieve` |
| Propose | `platforms/ims/v4_submit/submit_from_windows.py` (backend of `cli submit`) | M | run spec, payload | IMS job, payload store | the same script with `--retrieve-to` |
| Observe | `platforms/ims/check_queue.py --collect` with optional `--config` / `--web --snapshot`, both with `--full-snapshot` for the server | M | scheduler and authorized V4 records / snapshot | atomic snapshot / read-only HTTP | [dashboard](../../platforms/ims/dashboard/README.md) |
| Accept | `platforms/kaggle/check_logs.py` | M | live kernel log | stdout (progress) | the watcher |
| Accept | `platforms/kaggle/pair.py retrieve`, then `close` (judgement file to RML package; IMS: `platforms/ims/close.py`; a `cpu_test` experiment needs `--experiment`, no judgement; optional gptrans_t/2 plugin: `retrieve_family_outputs.py`) | M | stage dir, latest kernel version | retrieved lane files, `_summary.json`, closure package | `cli close` |
| Accept | `rml analyze` | M | saved predictions | analysis files | the decision |
| Accept | `platforms/local/accept_run.py` (`--diagnose`) | M | retrieved files | diagnosis, staged draft | the decision |
| Accept | `cli draft-closure` | M | retrieved files, role records | `closure_input.draft.json`, facts, role audit | the person who fills it |
| Accept | `platforms/local/accept_run.py` (`--closure-input`) | M | filled closure input | terminal records, derived RML | `rml check` |
| Archive | `rml check --frozen` (`--portable` skips and lists artifacts of records in `research_memory/archived_artifacts.json`) | M | all RML records | stdout (pass or fail) | the committer |
| Archive | `cli close --experiment experiments/<q> --verdict KEEP\|STOP\|INCONCLUSIVE` (`--execute`; INCONCLUSIVE needs `--route archive`) | M | terminal arms, retained final weight, RML inputs | Fixed order: weights retrieved, RML terminal, decision hash check, index and vault from the primary checkout, commit/merge, worktree removal (refused while another checkout names it), closure gate, allowlist-only push; a pair run takes the `pair.py retrieve` destination; reruns resume from real git/RML state; `PUSH_PENDING` or `CLOSED_RECLAIM_FAILED` exit 1 | the reporter |
| Archive | `platforms/local/close_experiment_gate.py --experiment experiments/<q>` (`--help`, `--no-reclaim`; auto-runs `platforms/local/reclaim_storage.py`) | M | evidence, RML, git, vault, nav tests, budget | per-gate PASS/FAIL + post-closure reclaim, exit 0 only if all pass | the reporter |
| Archive | `rml doctor` (read-only; only `--clean-staging --apply` deletes) | M | derived indexes | stdout (reads `completeness_report.json`) | the maintainer |
| Archive | `cli import-closure`; `cli reindex` (`--execute`; `--rml` also rebuilds `research_memory/derived` and the vault) | M | experiment branch; `experiments/*/` entry files | evidence paths on the parent branch; missing lines in `experiments/README.md` | the next planner |
| Archive | `rml terminal-rebuild --trajectory PATH` | M | trajectory | derived RML (recovery only) | `rml check` |

Stage 5 feeds stage 1: closure regenerates
[families.md](../../research_memory/derived/families.md), so the next round starts
from it. Closure also runs the vault refresh hook (see [VAULT](VAULT.md)).

## What a person decides

The commands never decide these. Each leaves a file that a later command checks
for shape, not for truth.

1. **Question and gate.** Write `experiment.json`, `protocol.md` and `decision.md`
   before `freeze-input`. Read the noise from `rml levers` and the family page;
   do not copy a gate from an older run.
2. **Pre-submit review.** A reviewer writes `pre_submit_review.json` (reviewer,
   verdict, reviewed commit, frozen source hash) after reading the frozen
   source. The hash covers the frozen `.py` files and `experiment.json`. The Kaggle
   submitter accepts the verdicts `APPROVE` and `APPROVE_WITH_CHANGES` only and checks
   the hash and commit, not the review's quality. This gate covers Kaggle only; the
   IMS submit script builds from a run template and does not read the record.
3. **Outcome and reason.** Choose each arm's outcome from the diagnosis and the
   gate, and write the decision file before `accept_run.py --closure-input`.
   Do not edit the decision after closure.
4. **Role states.** Give `--protected-role-use` only from observed facts.

### User phrase to action
| User phrase | Action |
|---|---|
| `GO` / "去做吧" | Run `cli submit --execute` on committed `experiments/<q>` (Kaggle or local; Colab or Modal: `platforms/watch.py run --execute`) |
| `CONFIRM_IMS` + job spec in same message | Read `platforms/REMOTE_HANDOFF.md`, then run `cli submit --execute` for IMS matching that spec |
| `PUSH_OK` | Perform one push outside the closure allowlist |
| `TAIL_EVAL <checkpoint>` | Run `platforms/local/pcqm_tail_holdout_eval.py` on that single named checkpoint only |
| Verdict `KEEP` or `STOP` | `cli close --verdict KEEP` (to `molgap-desktop`) or `STOP` (to `archive`) |
| Verdict `INCONCLUSIVE` routed to `archive` | `cli close --verdict INCONCLUSIVE --route archive` (keeps resume files) |

## Not in this table

`rml rebuild` (rerun only after a standalone canonical edit; closure already
rebuilds), `cli prepare-resume` and the paused-run path (see the
[quickstart](EXPERIMENT_QUICKSTART.md#paused-stop_for_cost-runs)), and the SCNet
route ([skill](../../skills/scnet-bw-dcu-molgap/SKILL.md)).

Other `rml` commands (rare or called by the commands above): `validate`, `status`, `package-ready`, `backtest-screening`, `plan`, `finalize`, `terminal-pipeline`, `legacy-terminal` (no `input_binding.json`: reviewed decision file to `terminal.json`), `recover-trace`, `replay-pool`, `backtest-policy`.
Other `cli` commands (called by the workflow scripts; see the [CLI reference](EXPERIMENT_CLI.md)): `locate-run`, `draft-role-audit`, `diagnose`, `validate-spec`, `package`, `preflight`, `launch-receipt`, `terminal`, `plan-prospective`, `check-release`, `check-acceptance`, `inspect-output`, `accept-terminal`, `prepare-workflow`, `prepare-family-training`, `accept-workflow`, `build-terminal`, `prepare-release`, `check-preparation`, `workflow-info`, `build-resume`, `source-dependencies`.
