# MolGap

Machine-learning prediction of gas-phase B3LYP and near-GW HOMO, LUMO, and
HOMO-LUMO gap for organic molecules.

Predictions are electronic-structure values, not experimental solid-state
IP/EA. The current recommended model, open decision gate, and remote jobs are
listed only in `CURRENT_STATE.md`.

## Navigation

Start with [AGENTS.md](AGENTS.md) for the rules and the experiment steps;
[ARCHITECTURE.md](ARCHITECTURE.md) maps code ownership. Commands, in order, are in the
[lifecycle map](docs/operations/LIFECYCLE_MAP.md). Query [RML](research_memory/README.md)
before opening a new research question. Platform submission and retrieval are in
[skills/](skills/README.md).

## Work tracks

| Track | Purpose | Promotion rule | Primary location |
|---|---|---|---|
| **A - Production** | The general PubChemQC/B3LYP model and the shipped database | Changes the production registry only after fixed external acceptance | `production/` and production-directed experiments |
| **B - Leaderboard** | Maximum PCQM Gap accuracy for a benchmark submission | Stays a task-routed specialist; never replaces Track A without a separate production gate | `experiments/pcqm_gine_expert/`, `experiments/pcqm_route_b/` |
| **C - Discovery** | Bounded screens that cheaply drop or find architectures | A result must transfer to the target domain before entering A or B | `experiments/resource_bounded_architecture/`, `experiments/qm9_architecture/`, `experiments/pubchemqc100k_architecture/` |

The flow is one way: Track C discovery, then target-domain validation, then A or B.
Names such as `route_b_fusion.py`, `pcqm_route_b.py` and `route_b_*` files are stable
identifiers older than this taxonomy, not track ownership; do not rename them. In prose say
**bounded 2D+3D fusion** for that architecture.

## Install

All worktrees share the repository virtual environment `.venv`. Do not run
`pip install -e` from a worktree, and reinstall nothing to switch checkouts:
`platforms/local/run.py` runs the checkout you are in.

On a new machine only, install the dependencies and then point the editable path file at an
ASCII junction (the checkout path is not ASCII-safe), from the primary checkout:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
cmd /c mklink /J C:\molgap-src "$PWD\src"
Set-Content .venv\Lib\site-packages\__editable__.molgap-0.1.0.pth C:\molgap-src -Encoding ascii
```

The last line matters: pip writes the real path into that file, and it must hold only the junction.
Platform-specific environments are documented by the relevant skill.

## Basic Inference

Choose the loader named in `CURRENT_STATE.md`. The repaired-2M pure-2D API, for
example, is used as follows:

```python
from molgap.inference import (
    load_repaired_2m_2d,
    predict_smiles_batch_repaired_2m_2d,
)

models = load_repaired_2m_2d()
valid_idx, predictions = predict_smiles_batch_repaired_2m_2d(
    ["Clc1ccc(cc1)C(=O)Nc1ccccc1"],
    models=models,
)
```

Outputs are ordered as `homo`, `lumo`, and `gap` in eV. `predictions[i]` belongs
to the input at `valid_idx[i]`; rows whose graph cannot be built are omitted
rather than filled, so join on `valid_idx` instead of assuming positional
alignment. Runtime constraints are defined in `AGENTS.md`.

## Public API

The lazy package exports and implementation live in `src/molgap/__init__.py`
and `src/molgap/inference.py`. Supported families include:

- repaired-2M pure-2D preset loading and batch prediction;
- registry-based single-hybrid loading and batch prediction;
- routed dual-GPS hybrid loading and batch prediction;
- legacy 3D-only helpers;
- conformer-ensemble helpers;
- Delta/UQ helpers for explicitly selected historical bundles.

Inspect function docstrings for return shapes and optional arguments. Do not
infer the recommended registry key from an old experiment document.
