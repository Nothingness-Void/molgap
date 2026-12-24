---
name: modal-molgap-workloads
description: Submit, watch, resume and retrieve a MolGap GPU job on Modal (paid per second), through platforms/modal/adapter.py.
---

# Modal MolGap

One arm on one GPU per job. Verified on Tesla T4 (2026-12-24): pause, resume, retrieval. `$python` is `D:/文档/molgap/.venv/Scripts/python.exe`. The whole manual (the `modal` block,
lane keys, placeholders, receipts, resume rules) is `& $python platforms/modal/adapter.py --help`; unattended: `platforms/watch.py --help`
(`modal.max_total_usd` caps all launches of one job, default `max_cost_usd`).

```powershell
& $python platforms/local/run.py -- submit --experiment experiments/<q>                      # dry run, no network
& $python platforms/local/run.py -- submit --experiment experiments/<q> --execute            # clean committed tree; spends money
& $python platforms/local/run.py -- status --experiment experiments/<q> --remote
& $python platforms/local/run.py -- submit --experiment experiments/<q> --execute --resume   # after PAUSED or FAILED, same commit
& $python platforms/local/run.py -- retrieve --experiment experiments/<q> --destination <new dir> --execute
& $python platforms/local/resources.py --modal                                               # this month's bill against the cap
& $python platforms/watch.py run --experiment experiments/<q> --repo-root . --arm <arm> --execute   # submit, resume, retrieve
```

Copy `experiments/infra_modal_smoke_20261224/` for a new job: `experiment.json` (the `modal` block) and one `arm.json`.
Give it its own `logical_run_id`: a job id that already has a receipt is refused.

## Machine setup (already done on the desktop)

The Modal SDK lives in its own environment (`%USERPROFILE%\.modal-client`), never in the research `.venv`. Credentials stay in `%USERPROFILE%\.modal.toml`; never copy them into Git, logs or an image. Check with
`& $env:USERPROFILE\.modal-client\Scripts\modal.exe token info --profile <account>` (tokens expire 2027-03-24).
The first job on a workspace builds the image (about 4 minutes).

## Rules that stop real losses

- Accounts (`modal.account` in `experiment.json`, caps in `platform.json`): `molgap` (workspace nothingness1744914510,
  cap $30) and `molgap-kasei` (workspace kaseichou, cap still null: ask the user to confirm its spend limit on
  modal.com/settings/usage first). Each has $30 of free credit a month. Setting or raising a cap is the user's decision.
  Jobs on different accounts may run together; each account runs one at a time.
- Once the job shows what you needed, stop: `modal app stop molgap-modal --yes`, then check `modal container list`
  (set `MODAL_PROFILE` to the account). The next submit deploys again by itself.
- A submission costs money: it needs the same authority as any paid run. Set `max_cost_usd` and `timeout_s` per job.
- `SUBMIT_UNKNOWN`: check the Modal dashboard before deleting the receipt. Never resubmit blind.
- Data: list every file under `datasets`; fixed shards only, never tail-holdout shards or protected roles. A dataset
  `ref` on the Volume is immutable: changed files need a new `ref`.
- A preempted input restarts by itself on the same code and continues from the trainer's checkpoint. If a deployed app
  keeps restarting, stop it the same way.
- Volume storage is billed while files stay. Remove a finished job after retrieval is checked:
  `modal volume rm -r molgap-jobs <job id>`.

## Not handled here

Lanes with `stages`, `data_preset` mirrors and two-card pairs (Kaggle only); RML closure from a Modal retrieval has not
been exercised. A `dataset_mount` copy of the input data may land in the job directory on the Volume.
