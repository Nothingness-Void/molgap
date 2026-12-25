# Experiment Addon Guide

Where to reuse instead of copy. Small model deltas start at the
[modular runtime](MODULAR_EXPERIMENT_RUNTIME.md).

## Pick the Operation

| Operation | Reuse owner |
|---|---|
| Shared K1/GPTrans execution, data, logs | [family training core](FAMILY_TRAINING_CORE.md) |
| Change a candidate within a registered family | family addon or mode hook plus frozen recipe config |
| Add a new family | one contract file plus the model module ([new family](#new-family)) |
| Train a registered family | [family_recipe_run.py](../../src/molgap/family_recipe_run.py): `main` |
| Resume or infer from a checkpoint | family loader and model factory; [inference.py](../../src/molgap/inference.py), [assets](../../models/README.md) |
| Analyze saved predictions | [analyze_pair.py](../../experiments/pcqm_gptrans_100k_transfer_control/analyze_pair.py): `paired_metrics` (align rows and roles first; its full CLI also runs inference) |
| Close and index evidence | [RML](../../research_memory/README.md), `cli close` |
| Submit or retrieve on a platform | the platform [skill](../../skills/README.md) |

Declare capabilities once in `src/molgap/model_families/<family>.py`; every registry is derived from it.

## New addon checklist

For a slot addon on GPTrans/2, once its model is *repeated*
([stages](EXPERIMENT_QUICKSTART.md#storage-addons-and-tests)):

1. **Module** `src/molgap/<name>.py`: the first docstring line says what it does; define `policy(...)`
   returning `FamilyModePolicy(construct=..., mount=...)` as in `gptrans_bond_local.py`; start new
   parameters at zero or identity.
2. **Contract:** one `(name, "1"): AddonContract(...)` in its family file's `ADDONS`: `family`, a new
   `exclusive_group`, `source_module`, `config_fields`, `family_versions=("2",)`,
   `execution_modes=(("2", "<mode>"),)`, `policy_hook="molgap.<name>:policy"`.
3. **Nothing else to register.** Unknown families, versions and modes fail closed.

## New family

1. `src/molgap/model_families/<family>.py`: `FAMILY = FamilyContract(...)` with its `FamilyExecution`
   (batch size, loader, substrate and backbone flags) and `ADDONS`; copy
   `gptrans_t.py`. Import only `common.spec`.
2. The model module, flat in `src/molgap/`. A whole model: an addon whose `policy_hook` returns
   `FamilyModePolicy(construct=lambda recipe, state: Model(), standalone_model=True)`; `forward(batch)` returns one value per molecule. `FamilyExecution.backbone` (used by
   mode `reference`) works only for a model with the GPTrans layout interface (`bind_model_layout`);
   any other model takes the standalone route and, without `backbone`, has no runnable `reference`.
