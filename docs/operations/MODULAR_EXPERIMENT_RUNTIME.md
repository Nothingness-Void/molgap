# Four modular experiment layers

This page owns the extension interfaces. These local tools grant no compute or role authority.

| Layer | Owner | Boundary |
|---|---|---|
| Substrate and addon | [model_substrate.py](../../src/molgap/model_substrate.py) | model hooks and parameter ownership; no training loop |
| Training and state | [shared core](FAMILY_TRAINING_CORE.md), [family_training_state.py](../../src/molgap/family_training_state.py) | optimizer and EMA order, Live/Raw/Clean actions; no submission |
| Contract and platform adapters | [spec.py](../../src/molgap/common/spec.py), `platforms/*/adapter.py` | optional `contract` block plus one-line JSON adapters; `src/` never imports `platforms/` |
| Source bridge | [source_dependencies.py](../../src/molgap/source_dependencies.py), [platforms](../../platforms/README.md) | reviewed import closure and prepared inputs |

## 1. Attach a small addon

Scientific identity lives in `AddonContract` and `TrainingAddon`; do not build a second registry.
`apply_addon(model, config)` mounts a module through `ModelSubstrate` at
`SlotBinding(family, SlotName, layer)`: `PRE_MESSAGE`, `POST_AGGREGATION` (layers from one) or
`PRE_READOUT` (layer `None`). K1 payloads are sparse, GPTrans payloads dense.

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
    return model
```

Weights serialize under `_molgap_addons.<name>`. Attachments compose in order; duplicates and wrong
contexts fail. Attach before building the optimizer, then seal; reattach before loading state.

## 2. Clean EMA

`FamilyTrainingState(live_model, raw_ema, clean_factory=...)` owns an independent Clean model.
`CalibrationPolicy` binds training rows, their order hash, batch size and a finite batch budget.
`calibrate_and_evaluate` updates only tracked BatchNorm buffers, rolls back on failure and leaves live
and raw EMA alone; raw updates make Clean stale. LayerNorm-only models have nothing to calibrate. It is
off unless the recipe asks for it.

## 3. Contract and adapters

The optional `contract` block in `experiment.json` declares `arms.<arm_id>.{entry,config,outputs}`
(under `experiments/<q>/`; `outputs.final_weight` names `selected_model`, `best_model` or `ema`), an
optional `task` (never a protected role) and an opaque `submit` block for the adapter. Adapters
implement `submit`, `status`, `retrieve`, print one JSON line (`ok`, `state`, `next`) and dry-run by
default; see [adding a platform](../../platforms/ADD_A_PLATFORM.md). A local run queues when the GPU is
busy. `retrieve --execute` writes `evidence_pack.json` and refuses protected paths.

## 4. Source closure

```powershell
.venv\Scripts\python.exe platforms/local/run.py -- source-dependencies --spec S --repo-root .
.venv\Scripts\python.exe platforms/local/run.py -- package --spec S --repo-root . --auto-dependencies --output O
```

Discovery reads static and literal imports without running them. Dynamic and wildcard imports are
reported for review (`--strict-dynamic` rejects them); it cannot prove closure for dynamic Python.
For CPU-only checks on Windows set `CUDA_VISIBLE_DEVICES=-1` before starting Python.
