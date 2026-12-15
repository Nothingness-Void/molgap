---
name: kaggle-molgap-workloads
description: Submit, monitor, retrieve and close MolGap experiments on Kaggle's dual T4 through one route, platforms/kaggle/pair.py.
---

# Kaggle MolGap

`$python` is `D:/文档/molgap/.venv/Scripts/python.exe`; `$profilePath` defaults to `D:/molgap-machine-profile.json`; `$credentials` is a key-file path
([account-and-cli](references/account-and-cli.md)), never printed.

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
```

- Read `plan` before `push`. A lane that ends early leaves its card idle; lanes with different comparability keys are not comparable. Two lanes by default; one lane needs an
  explicit `--allow-idle-gpu` authorization.
- One push per version. `ALREADY_PUSHED`, `PUSH_STATE_UNKNOWN` or a live version means read `status`; use `--new-push` only after reading why. Every attempt is written to
  `push_intent.json`.
- Exit 0 is complete. Exit 2, or a `PAUSED.json` / `pause_receipt.json`, is a normal pause: the next push resumes from the saved files.
- `cli submit | status | retrieve --experiment experiments/<q>` validates `experiment.json` and calls the same adapter. `upload-dataset` is always private.

## Rules that stop real losses

- Credentials must belong to the pair's `owner`; quota must cover the run's wall cap (default 11 h). Both are checked before the push. A queue response or a successful push is
  not training acceptance.
- Fixed PCQM 100K/500K datasets are read-only on every account, Colab and the school server: mount them, never recreate or re-export them. Tail-holdout rows and official
  valid/test data never go to Kaggle.
- No hand-run `kaggle.exe` loops or scratch status scripts; run the one-line monitor, retrieve, upload and push commands yourself, not through a cold-start agent.

## Monitors (read-only; `--help` owns the flags)

`platforms/local/resources.py` (local GPU and queue, Kaggle quota per account; `--ims` adds IMS, a live ssh query), `platforms/kaggle/check_logs.py --json` (live logs and
progress), `platforms/kaggle/dashboard.py live --open` (local UI).

## Close a retrieved run

Closing belongs to the lifecycle: [LIFECYCLE_MAP](../../docs/operations/LIFECYCLE_MAP.md) and "Draft, decide, close" in
[EXPERIMENT_QUICKSTART](../../docs/operations/EXPERIMENT_QUICKSTART.md). A pair run has no run id and no `input_binding.json`: close it with `rml legacy-terminal` (reviewed
decision, costs and roles files), then `rml terminal-pipeline`, then `cli close`. Run-keyed (frozen-route) runs use `accept_run.py --diagnose`, `draft-closure`, then
`accept_run.py --strict --closure-input`.

- `draft-closure --output-dir` must sit under `experiments/<experiment>/`. Run `research_memory` through the launcher (`run.py --module molgap.research_memory -- ...`), never
  `python -m molgap.research_memory`.
- Never rebuild after a successful closure; recheck with `--strict --dry-run` (plain `--strict` can write files).

## Only when needed

Input authoring: "Supply one human input" in `docs/operations/EXPERIMENT_QUICKSTART.md`. Account keys and legacy direct CLI: [account and CLI](references/account-and-cli.md).
Acquisition: [acquisition](references/acquisition-acceptance.md). Legacy GPU/3D/evaluation: [GPU guidance](references/gpu-training-evaluation.md). The registered-family route
(`submit_workflow.py`, `retrieve_family_outputs.py`, `gptrans_t/2` only) is frozen; its manuals are in git tag `pre-kaggle-reform-20261215`.
