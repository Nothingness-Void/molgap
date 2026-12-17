# How to add a platform (no base-code reading needed)

A platform is one directory, `platforms/<name>/`. Shared code (`src/molgap/*.py`) never names a platform; it asks the registry
(`src/molgap/platform_registry.py`). Delete the directory and nothing else breaks (the platform simply disappears from the list).

## 1. Files in your directory
| File | Required | Purpose |
|---|---|---|
| `platform.json` | yes | The descriptor. Plain data. Makes the platform exist. `name` must equal the directory name. |
| `adapter.py` | to submit | Command line with three verbs: `submit`, `status`, `retrieve`. Runs as a subprocess, prints ONE JSON line. |
| anything else | no | Your scripts, README, monitors. Put your own tests in `tests/test_<name>_*.py` and skip them when the directory is absent. |

## 2. `platform.json` fields (all optional except `name`)
```json
{"name": "colab",
 "default": false,
 "workflow_module": "molgap.colab_workflow",
 "bootstrap_entry": "platforms/colab/run_experiment.py",
 "worker_source_files": ["platforms/colab/run_experiment.py"],
 "host_only_files": [],
 "test_support_files": [],
 "layout_files": [],
 "local_gpu": false}
```
- Submittable = `platforms/<name>/adapter.py` exists (no flag). The CLI routes `submit/status/retrieve` for an experiment whose `experiment.json` has `platform.name == <name>` to it. No adapter = listed, not submittable.
- `default`: exactly ONE platform in the tree may say true; it is used only by old inputs that name no platform (new inputs must name one). Its `workflow_module` then offers `default_platform() -> dict` (the platform block, e.g. accelerator and device_count) and `derive_plan(value, authority, manifests) -> dict` (mounts/names derived from the input). Any `workflow_module` may offer its own `derive_plan`.
- `workflow_module`: dotted module that prepares a staged workflow (the "prepare-workflow" route). Needs `validate_plan`, `stage_inputs` (see `molgap.kaggle_workflow`). Omit it if your platform is submit-only.
- `bootstrap_entry`: worker entry file added to the source package.
- `worker_source_files`: files shipped to the worker; `host_only_files`: shared files left out of the runtime package (credentials, controllers; a file may also be a worker file for the older registered inventory); `test_support_files`: extra files the host test package needs.
- `layout_files`: names of spec files (inside `experiments/<q>/`) that mark an experiment as yours when it has no `experiment.json`.
- `local_gpu`: true if the platform runs on this machine's GPU: a non-CPU `--execute` first passes the local GPU check, and the shared trainer pauses on GPU memory pressure.
Place importable implementations in `platforms/<name>/molgap/` with unique module names. The host and worker can use the same `molgap.<module>` import. Workers receive only declared runtime files and must work without descriptors.
- For measured allocations, declare `execution_format`, `allocation_format` and `device_model`. Set `submission_journal` for bound resume receipts.
- For image checks, declare `image_file`, `image_builtin`, `image_env` and `image_env_var`. Declare the account lookup glob in `credential_glob` and any reviewed Python credential adapter in `credential_module`.

## 3. `adapter.py` skeleton (copy `platforms/local/adapter.py`, 150 lines, as a real example)
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import _emit, run_adapter

def _submit(args, exp_rel, exp_dir, spec, arm_ids):   # args.execute, args.resume, args.cpu_test, args.allow_idle_gpu, args.repo_root
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": spec.get("logical_run_id"), "arms": arm_ids, "receipt": None, "next": ""}, 0)
    ...  # push the job; then:
    return _emit({"ok": True, "state": "SUBMITTED", "job": "<id>", "arms": arm_ids, "receipt": None, "next": f"status --experiment {exp_rel}"}, 0)

def _status(args, exp_rel, exp_dir, spec, arm_ids):   # args.remote, args.retrieved_root
    return _emit({"ok": True, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}, "next": ""}, 0)

def _retrieve(args, exp_rel, exp_dir, spec, arm_ids): # args.destination, args.execute
    return _emit({"ok": True, "state": "DRY_RUN", "root": str(args.destination), "arms": {}, "next": ""}, 0)

def main(argv=None): return run_adapter(__doc__, _submit, _status, _retrieve, argv)
if __name__ == "__main__": raise SystemExit(main())
```
Rules: exactly one stdout line of JSON (`ok`, `state`, `next` always); dry run is the default and must change nothing; arm states are `COMPLETE`, `PAUSED`, `FAILED`, `UNKNOWN`; never touch paths with protected markers (`adapter_core._has_protected_path`).

## 4. Check it works
1. `python -m molgap.experiment_cli --repo-root . whoami` lists your name under `adapters`.
2. `python -m molgap.experiment_cli --repo-root . submit --experiment experiments/<q>` (no `--execute`) prints `"state":"DRY_RUN"`.
3. Test: copy `tests/test_platform_registry.py::test_fake_platform_listed_and_dry_run`; it builds a temp repo that holds only `platforms/fakeplat/{platform.json,adapter.py}` and one experiment, and asserts both lines above. Run `python scripts/acceptance_matrix.py` (PASS 8) and the tests that touch your platform.
4. Removal test: `git rm -r platforms/<name>` in a scratch clone; the full suite must still pass.

## 5. What you must not do
No platform name in `src/molgap/*.py` logic (a guard test enforces it; platform implementation modules such as `src/molgap/<name>_*.py` are allowed and are yours). No edits under `experiments/` or research-memory records.
