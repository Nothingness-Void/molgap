# Experiment Addon Guide

Where to reuse instead of copy. Small model deltas start at the
[modular runtime](MODULAR_EXPERIMENT_RUNTIME.md).

## Pick the Operation

| Operation | Reuse owner |
|---|---|
| Shared K1/GPTrans execution, data, logs | [family training core](FAMILY_TRAINING_CORE.md) |
| Prepare or accept a registered multi-arm run | `experiment_workflow.py`, `cli check-workflow`, [CLI](EXPERIMENT_CLI.md#commands) |
| Change a candidate within a registered family | family addon or mode hook plus frozen recipe config |
| Add a new family | one contract file plus the model module ([new family](#new-family)) |
| Train GPTrans | [pcqm_gptrans_v4.py](../../src/molgap/pcqm_gptrans_v4.py): `run_training` |
| Resume or infer from a checkpoint | family loader and model factory; [inference.py](../../src/molgap/inference.py), [assets](../../models/README.md) |
| Analyze saved predictions | [analyze_pair.py](../../experiments/pcqm_gptrans_100k_transfer_control/analyze_pair.py): `paired_metrics` (align rows and roles first; its full CLI also runs inference) |
| Attribute a result | [experiment_attribution.py](../../src/molgap/experiment_attribution.py): `analyze_family_pair` |
| Compare or accept artifacts | [comparison_readiness.py](../../src/molgap/comparison_readiness.py), `platforms/local/accept_run.py` |
| Close and index evidence | [RML](../../research_memory/README.md), [experiment_terminal.py](../../src/molgap/experiment_terminal.py) |
| Submit or retrieve on a platform | the platform [skill](../../skills/README.md) |

Declare capabilities once in `src/molgap/model_families/<family>.py`; every registry is derived from it.

## New addon checklist

For a slot addon on GPTrans/2, once its model is *repeated*
([stages](EXPERIMENT_QUICKSTART.md#storage-addons-and-tests)):

1. **Module** `src/molgap/<name>.py`: first docstring line is its `catalog --compact` purpose; define
   `apply_addon(model, config)` as in `substrate_scale_addon.py`; start parameters at zero or identity.
2. **Contract:** one `(name, "1"): AddonContract(...)` in its family file's `ADDONS`: `family`, a new `exclusive_group`,
   `source_module`, `config_fields`, `family_versions=("2",)`, `execution_modes=(("2", "composed"),)`,
   `apply_hook="molgap.<name>:apply_addon"`.
3. **Nothing else to register.**
4. **Check** on CPU: `platforms/local/run.py -- catalog --compact` shows it `runnable=true`.

A frozen nondefault base uses a registered `policy_hook` returning
`FamilyModePolicy(construct=..., mount=...)`. Unknown families, versions, modes and profiles fail
closed.

## New family

1. `src/molgap/model_families/<family>.py`: `FAMILY = FamilyContract(...)` with its `FamilyExecution`
   (artifact adapter name, batch size, loader, substrate and backbone flags) and `ADDONS`; copy
   `gptrans_t.py`. Import only `common.spec`.
2. The model module, flat in `src/molgap/`. A whole model: an addon whose `policy_hook` returns
   `FamilyModePolicy(construct=..., standalone_model=True)`. `FamilyExecution.backbone` (used by
   mode `reference`) works only for a model with the GPTrans layout interface (`bind_model_layout`);
   any other model takes the standalone route and, without `backbone`, has no runnable `reference`.
3. The frozen family runner still hashes `gptrans.py` and `pcqm_gptrans_v4.py` as the arm base of
   every family; a new family's own code is bound by its addon `source_sha256`.
