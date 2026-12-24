# Experiment quickstart

Run from the experiment worktree with `.venv\Scripts\python.exe` and `platforms/local/run.py`. The
[lifecycle map](LIFECYCLE_MAP.md) owns the command order, `--help` owns flags. Preparing something
grants no compute, protected role or promotion.

## Supply one human input

`cli submit --experiment experiments/<q>` reads `experiments/<q>/experiment.json` (dry run by default,
`--execute` submits). Copy a real one, for example
`experiments/pcqm_k1_tail_regularization_500k/experiment.json`: question, arms, addon and parameters,
authority and budget have no defaults. Local jobs go into `local_sched`; Kaggle builds `pair.json`
from the `submit` field; IMS reads the experiment's own `run_spec.json` or `serial_spec.json`.
`--resume` reads the pause markers. Two plain scripts need no `experiment.json`: pair them with
`platforms/kaggle/pair.py` ([Kaggle skill](../../skills/kaggle-molgap-workloads/SKILL.md)).

## Freeze and commit order

`freeze-input` binds the current `HEAD` as the source commit under
`<artifact_root>/runs/<logical_run_id>/<attempt_id>/inputs/`. Commit every input first
(`experiment.json`, `protocol.md`, `decision.md`, `STATUS.md`, any `authority_ref` file) and make no
commit until the submission is bound. A changed `experiment.json` needs a new `logical_run_id`; a new
attempt needs `retry_of` and a reconciled terminal state. An uncertain submission is reconciled on the
platform, never resent with a new name.

## Storage, addons and tests

The machine profile (`D:/molgap-machine-profile.json`, outside Git) names `python`, `data_root`,
`artifact_root` and `scratch_root`. Build infrastructure only when a model has earned it:

- *Candidate* (first trial): no new shared code; keep it in `experiments/<q>/`.
- *Promoted* (positive against its decision line): still build nothing.
- *Repeated* (another seed, scale or arm): register it once, as an addon
  ([checklist](EXPERIMENT_ADDON_GUIDE.md#new-addon-checklist)).

Test the flows you touched ([verification](INFRASTRUCTURE_VERIFICATION.md)). A local single-GPU
exercise is `cli prepare-family-training`, then `platforms/local/train.py --prepared P`.
