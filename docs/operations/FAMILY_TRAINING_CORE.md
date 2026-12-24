# Shared Family Training Core

Scope: K1 and GPTrans-T (`neural_atom_k1/3`, `gptrans_t/2`). One training algorithm for every
platform and scale. Platform skills own submission and retrieval; data adapters own pinned views.

## Code owners

| Owner (`src/molgap/`) | Responsibility |
|---|---|
| `family_training_core.py` | outer loop and zero-grad, backward, clip, optimizer, EMA order |
| `family_training_data.py` | manifest resolution, shard hash and row checks, train-only normalization, samplers |
| `family_training_recipe.py` | typed data, budget, schedule, tail and selection policies |
| `family_training_kernel.py` | model and addon factories, accelerated forward and backward, optimizer, EMA, evaluation |
| `family_model_ops.py`, `family_training_policy.py` | leaf operations and registered mode policies |
| `family_training_state.py` | live and raw EMA, optional Clean model and calibration |
| `family_training_loaders.py` | persistent train loader, bounded dev cache, resume cursor |
| `family_training_session.py` | schedule, train, dev, selection and resume lifecycle |
| `family_training_runner.py` | contract and role binding, native resume qualification, worker entry |
| `family_training_outputs.py` | atomic checkpoint and trace output, CPU inspection |
| `training_logging.py` | log cadence: `build_family_recipe(..., logging={"mode": "epoch"\|"seconds"\|"batches", "interval": n})`, default one line per pass |

## Data

A dataset is identified by its manifest hash, not its mount path; a declared path must match, and a
missing one needs exactly one file with that hash. Only the selected topology roles are opened.
Development is a range of official-train rows disjoint from training; official validation and test are
never traversed. Normalization comes from training labels only and is frozen in the recipe. 100K, 500K
and full differ in manifest counts, not code.

## Session and checkpoints

`FamilyTrainingSession` counts exact optimizer steps. A mid-pass checkpoint keeps model, optimizer,
schedule, EMA, RNG, recipe identity and sample cursor; another recipe or budget is not a resume. A
checkpoint counts only after it is fully published (`last_checkpoint.pt` is the commit point) and all
tensors are finite. SIGTERM pauses after the current batch; partial work is never a complete endpoint.
Final-only recipes open no development loader and create no fake predictions. Old checkpoints without
the current execution identity continue only with their frozen source package.

## Entry and addons

Build a `FamilyRecipe`, pass it to `experiment_execution.build_family_recipe`, then
`cli prepare-family-training --spec S --plan P --repo-root . --output O`
(`experiment_workflow.prepare_family_training`). Native preflight runs two two-step endpoints and one
resumed step. A new addon is a small model or loss hook plus registration
([addon guide](EXPERIMENT_ADDON_GUIDE.md)), not a new trainer, optimizer, loader or platform script.

## Accelerated execution

Registered K1 and GPTrans runs use accelerated execution with no slow fallback; do not wrap entries in
another backend or copy a trainer. GPTrans owners: `pcqm_gptrans_v4.py` (entry),
`gptrans_execution_backend.py`, `gptrans_execution_hotpath.py`, `gptrans_execution_tuning.py`,
`gptrans_bond_local.py` (degree-scaled true-bond addon, also `gptrans_degree_bond_local/1`). Defaults:
one Torch thread, one train worker, 256 MiB dev-tensor cache, foreach AdamW, cached EMA plans;
dev overflow streams every row.

### Shared refinements

The family kernel suppresses the deterministic safety fill during GPTrans training only (the previous
setting is restored; a fill-on reference state must match), validates the checkpoint payload once, and
selects weights inside one evaluation view. Model, precision, batch, sampler, schedule and EMA are
unchanged. `tests/test_gptrans_execution_refine.py` covers synthetic equality; CPU success is not GPU
qualification. Foreach AdamW is not bit-equal to the old optimizer path, so an old `foreach=False`
reference is not a strict comparator.

Native evidence (server `bdc4d238f4c628e745b74cea58d5fa50c0542e98`,
[snapshots](../../platforms/_records/integrations/gptrans_execution_tuning_v3/provenance.json)): 11.768%
lower stage wall over 40 of 60 epochs on T4x2, small MAE change with a row interval including zero. It
is not an architecture win, and no 500K or full gain is claimed.
