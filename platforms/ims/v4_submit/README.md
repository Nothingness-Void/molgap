# IMS V4 Submit Infrastructure

Turns a committed model variant into an IMS preflight-and-training chain without rebuilding data.
Mechanical infrastructure, not a scientific protocol. IMS access limits:
[REMOTE_HANDOFF](../../REMOTE_HANDOFF.md).

## Installed identities

- Boundary `/lustre/home/users/sm2/chou`; infrastructure `/lustre/home/users/sm2/chou/molgap-v4-submit`.
- Fixed datasets `ogb-train-100k`, `ogb-train-500k-scnet-v1`, `ogb-train-1m`, `ogb-train-full`
  (hashes frozen in the registry, rechecked at launch); runtime `ims-a100-torch271-v1`.
- The launcher refuses outside paths, duplicate run identities, non-BS128, non-FP32, tail batches,
  sealed roles, unsafe tar members and (single-recipe mode) training without an `afterok` preflight.

## Submit

1. Copy `run_spec.example.json` into the experiment and fill model, contract, resources, entrypoint,
   arguments and required outputs. Commit; the worktree must be clean.
2. Run a few small steps of the exact code locally (no full-chain rehearsal).
3. Run `.venv\Scripts\python.exe platforms\ims\v4_submit\submit_from_windows.py --spec D:\path\to\run_spec.json`
   with `MOLGAP_IMS_SSH_KEY` or `--key`. The frozen payload stays in `~/molgap-ims-payloads/<run_id>`
   (`MOLGAP_IMS_PAYLOAD_ROOT` overrides); `--payload` alone addresses it without the checkout.

Each run is immutable under `molgap-v4-submit/runs/<run_id>/`; failed staging is kept with an error
record and nothing is deleted recursively. `submission.json` records `preflight_submitting` or
`training_submitting` before each scheduler request; a lost reply becomes `*_unknown` and needs
scheduler reconciliation. `--status` reads the durable records; resubmitting a bound run only returns
the journal. Never change the run ID to get past an uncertain outcome.

**Maintenance guard** (code is the rule): refuses a submission inside the 24 h before 09:00 JST on the
first Monday of the month, or when now plus 1.25 x train walltime reaches it. It ignores queue wait, so
check expected start plus walltime yourself. No override exists.

## Standalone family models and resume

Family recipes (CutlassGT, GRIT-SPSE) run through `platforms/ims/run_family_training.py --recipe ...`
with an atomic `last_checkpoint.pt`; `--wall-s` (walltime minus 30 min) or SIGTERM exits 2 = `paused`.
Reconcile the old job (`jobinfo -c`), then add `--resume`: spec, contract and staged source must match,
and only `train.pbs` is resubmitted. For a completed run add `--retrieve-to DIR`: every
`required_outputs` file is verified against its worker digest; other files use the experiment's own
retrieval and acceptance.

## Serial chain: several recipes in one job

`"mode": "serial_chain"` (see `run_chain_spec.example.json`, `serial_spec.example.json`) submits one
training job, no preflight and no `afterok`; `platforms/ims/family_serial_run.py` runs the recipes in order.

- A failed item does not stop the next (retried on rerun up to `--max-attempts`, default 2); one that
  cannot fit the remaining wall is `SKIPPED_FOR_TIME`; a finished item is never redone.
- Exit codes: 0 done, 2 resumable, 1 failed with nothing to resume, 3 start-of-job check rejected.
  Resume with the same `submit_from_windows.py` command; a chain never resumes a single-recipe run id.
- Gates sit on the item they may skip: `dev_delta` (skip unless dev MAE of `a` minus `b` is at most
  -3.0 meV; check the confidence interval after retrieval) and `memory` (skip if 100K peak x 5 x 1.3
  exceeds half of the limit). A gate without input fails closed.
- `dataset_ids` replaces `dataset_id`; the serial spec hash is the run contract. Do not type wall or
  memory numbers: train args carry `--wall-s {train_wall_s}` and `--memory-limit-bytes {mem_bytes}`.
  Single-recipe specs may not use those placeholders.
- Spec rules: run id starts with a letter, `budget_s` at most walltime minus 1800 s, gates name earlier
  items, `extra_args` do not touch driver flags.
- Resources: `ngpus` 1-3, `ncpus` 8/16/32/48, at most 16 cores per GPU, `--cpus` equal to `ncpus`.
  Memory is proportional to cores (1.875 GB each, [jsub page](https://ccportal.center.ims.ac.jp/en/node/3642));
  chain mode sets no `mem=`. Points: 1 per core-hour plus 60 per GPU-hour. Unverified: whether the
  scheduler enforces that memory, and the H versus PN queue name (this adapter uses `-q H`).
- Peak memory (`ru_maxrss`) is the largest single process, not the sum: with fork workers keep the 0.5 limit.

The start-of-job check replaces the preflight receipt (`run_provenance.json` says `waived`): recipe and
manifest hashes, complete manifest, train and development rows ending at or before 3,250,000, row
identity, shard sizes, inputs, initial state, gate roles and CUDA device (`--accelerator`); any failure
writes `early_exit.json`. Shard content hashes are not re-read in the job.

The chain rehearsal tool `platforms/ims/family_serial_rehearsal.py` is optional, for changes to the
chain code itself (`spec --repo <worktree> --run-spec <path> --fixed-root <root> --work <dir>`).

## CPU test job and execution policy

`runtime_id` `ims-cpu-stdlib-v1` runs a stdlib-only core job on queue H: `dataset_id` `none`, `ngpus` 0,
`ncpus` 1/2/4, at most one hour, single recipe, with `"cpu_test": true` in the spec and `--cpu-test`
(both required). Example: `experiments/infra_cpu_test_ims_20261217/`.
`contract.execution_policy` `fast_amp_nondeterministic` (`amp-fp16`, tf32 off, chain mode,
`--execution-policy`) needs `platforms/ims/fast_recipe_run.py` in the source, else staging refuses.
