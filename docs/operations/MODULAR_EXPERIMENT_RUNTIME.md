# Four modular experiment layers

This page owns the extension interfaces. The [workflow](EXPERIMENT_WORKFLOW.md)
owns experiment routing; [research protocol](RESEARCH_PROTOCOL.md)
owns scientific comparison. These local tools grant no compute or role authority.

| Layer | Owner | Boundary |
|---|---|---|
| Substrate and addon | [model_substrate.py](../../src/molgap/model_substrate.py), existing Spec/execution registries | Model hooks and parameter ownership; no training loop |
| Training and state | [shared core](FAMILY_TRAINING_CORE.md), [family_training_state.py](../../src/molgap/family_training_state.py) | Optimizer/EMA order and explicit Live/Raw/Clean actions; no platform submission |
| Contract & platform adapters | [spec.py](../../src/molgap/common/spec.py), `platforms/*/adapter.py` | Optional `contract` block in `experiment.json` + subprocess 1-line JSON adapters (`submit`/`status`/`retrieve`); zero `src/` imports of `platforms/` |
| Source and platform bridge | [source_dependencies.py](../../src/molgap/source_dependencies.py), existing packager and [platforms](../../platforms/README.md) | Reviewed import closure and prepared inputs; platform skills own POST/reconciliation |

## 1. Attach a small addon

Keep scientific identity in `AddonContract` and `TrainingAddon`; these remain
the single declaration/execution registry. Do not create a competing registry.
A reviewed generic `apply_addon(model, config)` mounts an independent module
through `ModelSubstrate`. New slot hooks require no trainer mode branch.

`SlotBinding(family, SlotName, layer)` supports `PRE_MESSAGE`,
`POST_AGGREGATION`, and `PRE_READOUT`. Message/aggregation layers are one-based;
readout has no layer. K1 payloads carry sparse node/edge/aggregation context;
GPTrans payloads carry dense node/pair/mask context. Their types are distinct.

Example model delta:

```python
import torch
from torch import nn
from molgap.model_substrate import ModelSubstrate, ReadoutInput, SlotBinding, SlotName

class ReadoutGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, frame):
        return ReadoutInput(frame.embedding * self.gain)

def apply_addon(model, config):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, config["family"])
    owner.attach(config["name"], ReadoutGain(), SlotBinding(config["family"], SlotName.PRE_READOUT))
```

Freeze the family's supported typed config and source through the
[addon guide](EXPERIMENT_ADDON_GUIDE.md); this example adds no compute authority.

Weights serialize under `_molgap_addons.<name>`. Ordered attachments may compose;
duplicate names/modules and incompatible contexts fail. Detach removes hooks
and weights. Configure before optimizer construction, then seal. Registered
generic construction seals a root-attached substrate after addons and initialization;
wrapper factories must explicitly seal nested substrates. A sealed substrate
rejects attachment changes. Reconstruct attachments before loading
the tensor state. Retained scientific modes keep their frozen compatibility owner.

## 2. Calibrate and retain Clean EMA

Reuse the existing single update loop and EMA owner. Ordinary normalized Gap
uses one forward; historical two-forward objectives retain their declared loss.
Do not add a second EMA update after `kernel.step`.

`FamilyTrainingState(live_model, raw_ema, clean_factory=...)` owns an independent
Clean model. `CalibrationPolicy` binds accepted input/training-role identities,
actual source-row order SHA, exact batch size and a finite batch budget. Only
the declared training prefix is consumed. LayerNorm-only models have no tracked
BN to clean and must not claim a successful Clean-BN pass.

`calibrate_and_evaluate(policy, batches, forward=..., source_indices=...,
evaluator=...)` performs calibration before evaluation. It disables dropout,
updates only tracked BN buffers, and retains those buffers on success. Failure
rolls back; modes, momentum and global RNG are restored. Live and Raw EMA remain
unchanged. Raw updates invalidate Clean, including updates outside this owner.

The shared kernel's `forward(batch, model=clean_model)` reuses the owning family
forward without swapping Live parameters. `state_dict`/`load_state_dict` and
atomic `save`/`load` retain complete Clean buffers, calibration identity and
staleness. This is an optional checkpoint component: the session still owns
optimizer/scheduler/RNG/cursor IO. A new calibrated training contract must bind
its policy and selection/checkpoint adapter before remote release. Existing
recipes do not enable calibration implicitly.

## 3. Experiment contract and platform adapters

New model architectures, compute platforms, and task types extend without editing `src/molgap/`:
- **Optional `contract` block** in `experiment.json`: declares `arms.<arm_id>.{entry,config,outputs}` (`entry`/`config` under `experiments/<q>/`; `outputs.final_weight` must contain `selected_model`, `best_model`, or `ema` with a weight extension and never `prediction`/`oof`), optional `task` (`selection_split` must not be in `PROTECTED_ROLES`), and opaque `submit` passed to the platform adapter.
- **Subprocess JSON adapters** (`platforms/<name>/adapter.py`): implement `submit`, `status`, and `retrieve`, emit exactly one compact UTF-8 JSON line (`ok`, `state`, `next`), dry-run by default without network or repo edits, and pass the parametrized contract test in `tests/test_modular_experiment_cli.py`.
- **Entry verbs:** `cli whoami`, `submit`, `status`, `retrieve`, `close` dispatch by file existence only (no `platforms/`/`experiments/` imports). `retrieve --execute` writes read-only `evidence_pack.json` (`pack: 1`; per-arm state, curve pointers, paired deltas on `internal_development`, RML lines marked `comparable: unchecked`) and refuses protected-role paths. A `local` run checks external VRAM and pauses with `reason: gpu_busy`. `close` refuses unless every arm is terminal and a protected final weight exists, then runs RML terminal, git merge, closure gate and allowlist-only push (no `.pt`/array suffixes, 2 MB cap), skipping steps whose real git/RML postcondition already holds. Legacy `sandbox` is archived at `pre-infra-slim-20261209`.

## 4. Discover, package and hand off

For CPU-only regression on Windows, set `CUDA_VISIBLE_DEVICES=-1` (and the
applicable HIP/ROCR masks) before starting Python, then verify CUDA is unavailable.
An empty PowerShell environment assignment can remove the variable rather than
hide accelerators. Do not replace real runtime checks with fake GPU metadata.

```powershell
& $python platforms/local/run.py -- source-dependencies --spec $spec --repo-root .
& $python platforms/local/run.py -- package --spec $spec --repo-root . --auto-dependencies --output $freshPackage
& $python platforms/local/run.py -- prepare-family-training --spec $spec --repo-root . --plan $plan --auto-dependencies --output $freshPrepared
```

AST discovery follows static and literal imports, including function-local
imports and selected lazy package exports. It reads source without executing it;
third-party packages are reported, never copied. Dynamic or wildcard imports remain
reported review obligations; `source-dependencies --strict-dynamic` rejects
detected unresolved calls. AST cannot prove closure for arbitrary dynamic Python.
Existing source confinement, credential/link rejection, committed-byte
verification and actual isolated release/bootstrap imports remain mandatory. Explicit historical inventories keep their original path when the flag is absent.

Prepared jobs reuse the existing worker/preflight, receipts and platform skills.
The CLI does not submit. Accepted fixed graphs precede GPU work; continuation
requires owning acceptance and budget checks, not a sandbox green light.

## Desktop integration boundary

This reusable port originates from server `938ddc11`, reviewed at `ded33bea`.
It retains desktop K1/GPTrans accelerated trainers, scientific modes, target
bindings, runtime checks and V5/RML gates. It does not import server research,
control, campaign transport or queue state.

The declaration builder preserves desktop K1 seed semantics: the retained v2
joint addon still uses seed42 even for initialization43; v3 follows the explicit
initialization seed. Capability queries return no preparation entry when this
checkout has no matching route. Generic packages select their own factory,
addon and serialization roots, not the local baseline sandbox inventory.

The generic `graph-screen-v1` owner is an opt-in registered factory ABI for
compatible pure-2D normalized-Gap contracts, not a replacement for existing
accelerated family sessions. Its checkpoint continuation is owned by
`graph_screen_training`; the weights-only CPU loader and structural RNG gate
are shared in `training_reproducibility`. It does not add a desktop transport
or remote release adapter. Source hashes and native qualification are required
for new payloads; historical frozen packages remain unchanged.

The generic screen has a bounded local-CPU/Kaggle-T4 execution policy, not an
IMS/DCU/full-data trainer. Cross-scale K1/GPTrans continue through the existing
family sessions and their owning platform skills.

The shared core connects ordered slots to the accelerated forward and optimizer. Explicit `clean_bn`
recipes retain Clean state in session checkpoints and select/evaluate it through
the same lifecycle; no calibration is enabled by default. Use the
[two-family examples](FAMILY_TRAINING_EXAMPLES.md), not a copied legacy runner.
Dynamic dependency reports still require review and isolated imports.
