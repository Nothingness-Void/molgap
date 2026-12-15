---
name: molgap-experiment-reuse
description: Reuse existing MolGap owners when changing trainers, packaging, submission preparation, acceptance or RML closure. Not needed for routine command execution or healthy monitoring.
---

# MolGap experiment reuse

Use the selected checkout and its project Python. Follow its `AGENTS.md` for
ownership and authority. Reuse is not permission to train, retry, consume a
protected role or promote a model.

## Choose the existing entry

| Task | Existing entry |
| --- | --- |
| Submit a Kaggle experiment (any two scripts) | Platform skill: `platforms/kaggle/pair.py` (frozen registered family: `submit_workflow.py`) |
| Recover interrupted preparation (frozen family route) | Same submitter with `--prepared ... --recover-prepared`; retain original identity |
| Prepare a paused Kaggle continuation (frozen family route; a pair run: `pair.py push --execute --new-push`) | Run-ID prepare-resume with --paused-root from all-arm retrieval; use --resume-prepared for successor retrieval and closure. |
| Retrieve known Kaggle outputs | `platforms/kaggle/pair.py retrieve` (frozen family route: `retrieve_family_outputs.py --all-arms`); it pins the receipt version's manifests itself |
| Diagnose/accept a retrieved run | `platforms/local/accept_run.py`; run identity, reviewed closure input and `--strict` where applicable |
| Local single-model exercise or closure | `platforms/local/train.py`; its `--accept-only` route handles local prepared runs |
| IMS / SCNet workload | Its platform skill and existing adapter, not Kaggle's front door |
| Change a model or Addon | Existing family trainer, catalog and output owners; read the applicable section of `docs/operations/EXPERIMENT_ADDON_GUIDE.md` |

Routine use does not require inspecting Python signatures or reading tests.
Read `docs/operations/EXPERIMENT_QUICKSTART.md` only for a missing input shape;
read the matching CLI section for advanced options. Do not chain low-level
validation commands before a front door that already performs them.

For prior art, start with RML lookup --mechanism or --family plus --compact.
Always pass --repo-root for the owning worktree. Open the linked decision for a
contract-negative record with no structured effect. Use the strict published
acceptance entry before reusing an existing result as evidence.

## When implementation is required

Name the existing owner and the specific unsupported behaviour in the work
update. Inspect that callable and its nearest real caller/test, then make the
smallest change there. Use [entrypoints](references/entrypoints.md) only when the
owner is unclear. This is navigation, not another mandatory report or checklist.

Shared code belongs in `src/molgap/`; experiment wrappers stay thin. Reuse
identity, atomic IO, packaging, family training, saved-prediction analysis and
terminal helpers. Do not copy a whole experiment or create a parallel framework.
Keep active frozen payloads unchanged. Tests follow the repository's affected
fixed nodes; strengthen an existing flow instead of adding a default test gate.

## Important capability limits

- For saved predictions use `diagnose`; for frozen-checkpoint inference use the
  accepted loader and matching factory. Neither grants role access.
- A prepared directory is not a submission; a receipt or scheduler completion
  is not scientific acceptance. Resolve unknown remote effects in the original
  platform journal before a successor.
- Acceptance generates objective evidence. Outcomes, decisions and observed
  protected-role use must be supplied from actual facts; missing evidence stays
  pending. RML entry alone does not establish strict replay qualification.

Report the executed path, any substitutes and remaining blockers. Do not claim
completeness from test counts. Follow the repository's terminal-attribution rule
before selecting another unrelated scientific module.
