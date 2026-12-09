# Experiment Addon Guide

Start with the [quickstart](EXPERIMENT_QUICKSTART.md); use this page to locate
the implementation owner. Use the [modular workflow](EXPERIMENT_WORKFLOW.md) for the registered prepare,
platform handoff and acceptance path. This page is the short reuse map; linked
contracts own detailed schemas and evidence rules.

Declare capabilities once in `experiment_catalog.py`; execution adapters are
derived from its typed family/addon metadata. New catalog entries still require
their actual implementation and applicable qualification.

Small registered model deltas start at the
[four-layer runtime](MODULAR_EXPERIMENT_RUNTIME.md): attach/seal hooks, explicit
state, one-batch sandbox, then source closure. Do not copy a trainer or launcher.

## Pick the Operation

| Operation | Reuse owner | Boundary / next pointer |
|---|---|---|
| Desktop/server common mechanisms | [Common API](../../src/molgap/common/README.md) | Explicit question/config facts; reuse declaration, identity, SDK and pinned retention owners. No machine-specific controller dependency. |
| Shared K1/GPTrans execution and data | [Core, recipe, data, kernel, loader and session owners](FAMILY_TRAINING_CORE.md) | Reuse the common loop and family hooks; the migration status distinguishes implementation primitives from a released cross-scale workflow. |
| Configure training logs | [Standard training logging](TRAINING_LOGGING.md), `build_family_recipe(..., logging=...)` | Shared sessions automatically emit fixed metric/state fields; choose epoch/seconds/batches in the contract, without a custom printer or timer. |
| GPTrans accelerated training | [Default execution](GPTRANS_EXECUTION.md), `pcqm_gptrans_v4.py` native entrypoints | Automatic for registered preflight/training; new identity and native gates remain mandatory. No manual backend wrapping. |
| K1 accelerated training | [Default execution](K1_EXECUTION.md), `experiment_execution.py`: `build_family_recipe` | Automatic base, including no-addon baseline. Scientific addons reuse it; execution-only addons are retired. |
| Prepare or accept a registered multi-arm run | `experiment_workflow.py`, local [CLI](EXPERIMENT_CLI.md) | The [workflow](EXPERIMENT_WORKFLOW.md) owns the concise plan and lifecycle. |
| Check a fresh workflow before staging | `experiment_cli check-workflow`, `experiment_workflow.check_workflow_readiness` | Read-only recipe/profiler and prospective RML-policy validation, not publication or execution authority. |
| Build execution-comparison declarations | [Common declarations API](../../src/molgap/common/README.md), existing Spec/RML owners | New questions supply an explicit profile. `execution_comparison.py` retains historical T4 compatibility and its owning acceptance-envelope writer; do not copy its frozen defaults. |
| Draft a fixed100K K1 pair | Archived at git tag `pre-infra-slim-20261209` | Historical sealed K1 helper; restore from tag only for replay. |
| Historical K1 speed diagnostic | [Accepted10ep record](../../experiments/pcqm_k1_fused_layout_speed/README.md) | Retired live runner; replay only with its frozen source package. New experiments use `platforms/kaggle/experiment_ops.py`. |
| Locate shared-session hotspots | [Session profiler](FAMILY_EXECUTION_PROFILE.md) | Archived at git tag `pre-infra-slim-20261209`. |
| Profile shared sessions against frozen historical source | Archived at git tag `pre-infra-slim-20261209`; [synthetic contract](../../experiments/family_session_execution_speed/protocol.md) | Historical diagnostic; restore from tag only for replay. |
| Diagnose fixed-index loading or block/bucket sampling | Archived at git tag `pre-infra-slim-20261209`; [bounded example](../../experiments/pcqm_input_pipeline/README.md) | Historical diagnostic; restore from tag only for replay. |
| Train GPTrans | [pcqm_gptrans_v4.py](../../src/molgap/pcqm_gptrans_v4.py): `run_training` | The September full-role runner is archived (reference only); new GPTrans work uses the registered family trainer. |
| Train EdgeState | Archived at git tag `pre-infra-slim-20261209` | Restore from the tag only for a historical replay. |
| Change a candidate within a registered family | Family addon/mode hook plus frozen Spec recipe/config | Reuse the registered model, trainer, resume and output owners. See [profiles](EXPERIMENT_FAMILY_WORKFLOW.md). |
| Add a new family | Spec contract, one training adapter, model/trainer, output profile and source inventory | See `experiment_spec.py`, `experiment_execution.py`, and [workflow registration](EXPERIMENT_WORKFLOW.md). |
| Resume or infer from a checkpoint | Family resume loader/model factory; public [inference.py](../../src/molgap/inference.py) | Start at the accepted checkpoint owner and [asset map](../../models/README.md). |
| Clean retained K1 inference | Archived at git tag `pre-infra-slim-20261209` | Historical sealed K1 helper; [qualification example](../../experiments/pcqm_k1_consistency_fusion_transfer/protocol.md). |
| Post-training attribution and failure-mode diagnosis | [experiment_attribution.py](../../src/molgap/experiment_attribution.py): `analyze_family_pair`; [CLI contract](EXPERIMENT_CLI.md#commands) | Reuses shared-session artifact inspection and typed recipes; reports paired errors, shift/tails/strata, oracle blend, trace windows and native cost without granting scientific or replay acceptance. |
| Analyze saved predictions | [analyze_pair.py](../../experiments/pcqm_gptrans_100k_transfer_control/analyze_pair.py): `paired_metrics` | Align identities and roles first; do not run it as prediction-only analysis because its full CLI also performs checkpoint inference. |
| Describe retained K1 trace pairs or raw/clean endpoint errors | Archived at git tag `pre-infra-slim-20261209` | Historical sealed K1 analysis helper; restore from tag only for replay. |
| Bind source and local observations | [local CLI](EXPERIMENT_CLI.md) and shared identity/package owners | `run-diagnostic` does not load checkpoints or run inference. |
| Accept artifacts and qualify a comparison | [family output hooks](EXPERIMENT_FAMILY_WORKFLOW.md), [comparison_readiness.py](../../src/molgap/comparison_readiness.py) | Mechanical inspection, scientific comparison, runtime qualification and promotion keep their separate gates under the [V5 contract](MOLGAP_COMMON_DIRECTION_V5_FINAL.md). |
| Close and index evidence | [RML entry](../../research_memory/README.md), [lifecycle](../../research_memory/LIFECYCLE.md), [experiment_terminal.py](../../src/molgap/experiment_terminal.py) | Query canonical evidence first; never hand-edit derived indexes. |
| Submit, reconcile or retrieve on a platform | Platform skills and existing adapters | Use `kaggle-molgap-workloads`, `ims-molgap-workloads`, or `scnet-bw-dcu-molgap`; see [platform routing](../../platforms/README.md) and the [prepared Kaggle adapter](KAGGLE_WORKFLOW_SUBMISSION.md), which journals uncertain publication/POST outcomes instead of resubmitting. |

## New addon checklist

For a slot addon on the shared K1/3 or GPTrans/2 recipe, once its model is *repeated*
([stages](EXPERIMENT_QUICKSTART.md#storage-addons-and-tests)). Each step was run on a
throwaway K1 `post_aggregation` gain on 2026-11-01.

1. **Module.** Add `src/molgap/<name>.py`. The first docstring line is the
   `catalog --compact` purpose. Define `apply_addon(model, config)`: take
   `model._molgap_substrate` or create `ModelSubstrate(model, family)`, then
   `owner.attach(config["name"], module, SlotBinding(family, SlotName.<SLOT>, layer))`
   and return the model. `substrate_scale_addon.py` is the template. Slots
   (`model_substrate.py`): `PRE_MESSAGE` (field `node`), `POST_AGGREGATION`
   (K1 `aggregated`, GPTrans `node_update`), `PRE_READOUT` (`embedding`, layer `None`).
   Start parameters at zero or identity.
2. **Catalog entry.** Add one `(name, "1"): AddonContract(...)` to `ADDONS` in
   `src/molgap/experiment_catalog.py`: `family`; a new `exclusive_group`
   (addons with the same group cannot compose); `source_module`;
   `config_fields` as `AddonConfigField(key, value=...)` (literal), or `kind=
   "integer"` with bounds, or `"initialization_seed"`; `family_versions=("3",)`;
   `execution_modes=(("3", "composed"),)`; `apply_hook="molgap.<name>:apply_addon"`.
   The hook must end in `:apply_addon` and live in `source_module`.
3. **Compiler.** Nothing else to register. `experiment_execution.py` derives the
   adapter from `execution_modes`, and the source inventory adds `source_module`.
   An addon with a `policy_hook` or `extra_source_files` also lists those here.
4. **Local test, no Kaggle** (CPU, `CUDA_VISIBLE_DEVICES=-1`):
   - `python -m molgap.experiment_cli catalog --compact` shows
     `addon <name>/1 (...) runnable=true | registered for compiler family ...`.
   - After the Spec exists: `experiment_cli sandbox --spec ... --arm candidate --plan ...`
     ([quickstart](EXPERIMENT_QUICKSTART.md#happy-path)).
5. **Do not touch** trainers (`family_training_runner.py`, `k1_screen_training.py`,
   `pcqm_gptrans_v4.py`), `experiment_execution.py`, `experiment_source_inventory.py`,
   other `ADDONS` entries, anything under `experiments/` you do not own, or
   `research_memory/derived/`. Then follow the quickstart from
   "Supply one human input".

## Addon boundary

The family trainer owns construction, loading, optimizer, selection and resume.
For a frozen nondefault base, a registered `policy_hook` supplies
`FamilyModePolicy(construct=..., mount=...)`: construct returns the base;
`mount(recipe, model)` attaches parameters after strict loading and returns the model.
Use the existing substrate; the loader seals it before optimizer/EMA creation.
Slot-only addons retain `composed`; no separate training or packaging path is needed.

Unknown families, addon versions, modes and output profiles fail closed. A Spec
that passes structural validation is not thereby executable, GPU-qualified,
scientifically accepted or authorized. Platform submission and remote state
remain with the applicable platform skill and adapter. The main
[workflow](EXPERIMENT_WORKFLOW.md) owns the supported registry and minimal plan.
