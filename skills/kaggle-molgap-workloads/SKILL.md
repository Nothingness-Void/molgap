---
name: kaggle-molgap-workloads
description: Submit, monitor, retrieve and close MolGap experiments on Kaggle's dual T4 through one route, platforms/kaggle/pair.py.
---

# Kaggle MolGap

`$python` is `D:/文档/molgap/.venv/Scripts/python.exe`. Credentials come from the machine profile by the pair's `owner` ([account-and-cli](references/account-and-cli.md)); keys are
never printed.

## One route for every model script

`pair.py` puts any two repo scripts on one dual-T4 kernel, one lane per card. A lane is an `arm.json` beside the script; it may list stages (`A`, then `B`) that run on the same
card and resume after a pause. No registry, no per-experiment packaging or push code. `pair.py --help` is the whole manual: lane keys, pair file, placeholders, resume, exit
codes.

```powershell
& $python platforms/local/resources.py route --hours H [--resumable]   # which platforms can hold the job; it only rejects
& $python platforms/kaggle/pair.py plan $pair                          # no network: stages, hours, idle share, comparability key
& $python platforms/kaggle/pair.py push $pair --execute                # clean committed tree, quota and owner check, one push
& $python platforms/kaggle/pair.py status $pair [--remote]
& $python platforms/kaggle/pair.py retrieve $pair --destination $out   # latest version only; writes _summary.json
& $python platforms/kaggle/pair.py close --retrieved $out --judgement $j [--execute]   # the closure package; checks only without --execute (a cpu_test experiment: --experiment experiments/<q> instead of --judgement)
```

- Read `plan` before `push`. A lane that ends early leaves its card idle; lanes with different comparability keys are not comparable. Two lanes by default; one lane needs an
  explicit `--allow-idle-gpu` authorization.
- One push per stage directory (kernel slug + commit). A rerun at the same commit returns `ALREADY_PUSHED` (exit 0, nothing runs). A lost response or crash leaves
  `PUSH_STATE_UNKNOWN` (exit 1), also when it happened at an earlier commit: read `status`, never push again blind. `push_intent.json` is written just before the POST.
  While any version of the kernel is unfinished a push is BLOCKED (exit 2); `--new-push` pushes another version after you read why, and the quota and owner checks still apply.
- `pair.py` exits 0 ok, 1 push or verification failure, 2 blocked or invalid input. Inside the kernel a lane script that exits 2, or exits 0 leaving `PAUSED.json` /
  `pause_receipt.json`, has paused, not failed; finished stages (`stage_<name>.done`) are skipped next time. Resume: read `status`, then `push --execute --new-push` (or push at a
  new commit). `resume.required_files` (default `last_checkpoint.pt`, `train_log.jsonl`) are restored for each stage.
- `cli submit | status | retrieve --experiment experiments/<q>` validates `experiment.json`, builds the pair file from its `submit` field (`platforms/kaggle/lanes.py`) and calls the same adapter; `submit --resume` checks local pause markers in dry runs and remote output with `--execute`, then adds `--new-push`. `upload-dataset` is always
  private.

## Rules that stop real losses

- Credentials must belong to the pair's `owner`; quota, `resume.kernel` existence, and mounted datasets are checked before the push (omit `resume.kernel` on initial push; keep local smoke checks to 20-50 steps, not a full pass). A queue response or push is not acceptance.
- Fixed PCQM 100K/500K datasets are read-only on every account, Colab and the school server: mount them, never recreate or re-export them. Tail-holdout rows and official
  valid/test data never go to Kaggle.
- No hand-run `kaggle.exe` loops or scratch status scripts; run the one-line monitor, retrieve, upload and push commands yourself, not through a cold-start agent.
- Monitors are read-only and `--help` owns their flags: `platforms/local/resources.py` (alerts first; local GPU and queue, Kaggle quota and pairs; `--ims` adds IMS, a live ssh query),
  `platforms/kaggle/check_logs.py --json owner/slug` (a pair kernel is not found automatically), `platforms/kaggle/dashboard.py live --open`.

## Close a retrieved run

A pair run has no run id, so it closes through the legacy route: a package of metadata (`CONTEXT_ONLY`), not a strict acceptance. Write one judgement file (you decide the
outcome, effect, roles and verdict; `pair.py close --help` lists the keys), run `pair.py close` (checks only, then `--execute`), then run the `cli close` line it prints (`--execute` registers and commits locally; adding `--push` merges or archives and pushes: only with the user's yes).
Run-keyed (frozen-route) runs use `accept_run.py --diagnose`, `draft-closure`, `accept_run.py --strict --closure-input`.

- Run `research_memory` through the launcher (`run.py --module molgap.research_memory -- ...`), never `python -m molgap.research_memory`. Never rebuild after a successful
  closure; recheck with `--strict --dry-run` (plain `--strict` can write files). If only the derived-index update failed after a closure, recover with `run.py --module molgap.research_memory -- --repo-root . terminal-rebuild --trajectory PATH`.

## Only when needed

Input authoring: "Supply one human input" in `docs/operations/EXPERIMENT_QUICKSTART.md`. Account keys and legacy direct CLI: [account and CLI](references/account-and-cli.md).
Acquisition: [acquisition](references/acquisition-acceptance.md). Legacy GPU/3D/evaluation: [GPU guidance](references/gpu-training-evaluation.md). The registered-family route
(`submit_workflow.py`, `retrieve_family_outputs.py`, `gptrans_t/2` only) is frozen on git branch `archive` (`archive/gptrans_t2/`); manuals: git tag `pre-kaggle-reform-20261215`.
