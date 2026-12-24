# Architecture

This file answers one question: **to change behavior X, which code owns it?**
For live model recommendations and job status read [CURRENT_STATE.md](CURRENT_STATE.md);
for tracks read [README](README.md#work-tracks); for naming read [NAMING.md](NAMING.md);
for workflow order read [LIFECYCLE_MAP.md](docs/operations/LIFECYCLE_MAP.md) and
[EXPERIMENT_QUICKSTART.md](docs/operations/EXPERIMENT_QUICKSTART.md).

## Core Boundaries

- Reusable code lives in `src/molgap/`; `production/*/scripts/`, `experiments/*/`, and `platforms/local/` wrappers stay thin.
- Evidence lives in `experiments/` and `platforms/_records/` and never supplies runtime logic (never treat `experiments/_closed/` scripts as active CLI behavior).
- Model assets live in `models/` (authoritative registry in `src/molgap/constants.py`); archived code lives on `archive` branch.
- Active CLIs resolve paths from the stage roots in [constants.py](src/molgap/constants.py).

## The 500K distance-front / Gap-back chain

`src/molgap/front_back/` owns the three stages `pretrain` (M2), `front` (M1, or the 3.0M half front) and `back` (C1),
polar-H nodes and the compiled forward; the entry script's `--help` lists the choices. A new experiment keeps only its own
folder: its entry script calls `main`, fixing what it changes, and a new loss is a subclass of a task in `tasks.py`,
whose file joins the checkpoint identity.
Experiments before 2026-12-24 keep their own copies; their checkpoints load here but do not resume here.

```python
# experiments/<q>/train.py  (pair.py or local_sched runs it with --out DIR --front F --pretrained M2)
from molgap.front_back.run import main
from molgap.front_back.tasks import BackTask

class Weighted(BackTask):
    def loss(self, batch, rows, step):
        total, metrics = super().loss(batch, rows, step)
        return total + 1e-4 * self.model.dist_in.mlp[2].weight.square().sum(), metrics  # your change

if __name__ == "__main__":
    raise SystemExit(main(stage="back", task=Weighted, overrides={"lambda_denoise": 0.1}))
```

## Active Core Ownership

### Local CLI, Launchers, Platform Adapters & Dashboards
| Path | Owns |
|---|---|
| `platforms/local/run.py` | Selected-checkout launcher (uses worktree `src/` with primary `.venv`) |
| `platforms/local/accept_run.py` | Local acceptance & `--closure-input` wrapper over `accept-workflow` |
| `platforms/local/resources.py` | Run once for JSON with alerts first (exit 3 on alerts). Each platform owns its limits in `platform.json` (`resources`) and probes in `resource_monitor.py`. IMS requires `--ims`. |
| `platforms/kaggle/molgap/kaggle_credentials.py` | Select accounts for submission, monitoring and receipt retrieval. Edit default account paths only in `platforms/kaggle/platform.json` under `accounts`. |
| `platforms/local/local_sched.py` | Local job scheduler: durable priority queue for the one GPU and the CPU/RAM budget, per-job RAM/wall/VRAM limits, survives agent sessions (`gpu_lock.py` is its card-lock library) |
| `platforms/local/infra_budget.py` | Standalone infra size check against `docs/operations/INFRA_BUDGET.json` |
| `platforms/local/reclaim_storage.py` | Automatic closed-experiment & host-cache storage reclamation (receipted; invoked by closure gate and RML closure) |
| `platforms/local/agent_infra_bench.py` | Full 13-task agent infra A/B benchmark & `IMPROVED` gate (`--base` vs `--candidate`) |
| `src/molgap/experiment_cli.py` (entry and dispatch; `experiment_cli_parser.py`, `_platform.py` verbs, `_close.py`, `_runs.py`), `src/molgap/experiment_input.py`, `src/molgap/experiment_run.py`, `src/molgap/local_runtime.py` | Unified local CLI ([EXPERIMENT_CLI.md](docs/operations/EXPERIMENT_CLI.md)), human-input freeze/compile, frozen-run lifecycle |
| `src/molgap/experiment_workflow.py`, `platforms/kaggle/molgap/kaggle_workflow.py`, `platforms/kaggle/molgap/kaggle_journal.py` | Platform-neutral preparation, Kaggle release binding, journaled submission state machine (`PHASE_NEXT`, `SUBMIT_UNKNOWN`) |
| `platforms/<name>/adapter.py` (kaggle, colab, ims, local), `platforms/adapter_core.py` | Platform plugins: subprocess 1-line JSON adapters (`submit`/`status`/`retrieve`) invoked by `experiment_cli.py`; shared helpers live in `adapter_core.py`, so a new platform is one small adapter; `platforms/watch.py` runs any adapter with a `watch` block in `platform.json` to its end (no per-experiment watcher) |
| `platforms/kaggle/pair.py`, `platforms/kaggle/kernel_download.py` | Kaggle pair submission, retrieval of the latest kernel version and legacy closure (`pair.py close`; IMS: `platforms/ims/close.py`; shared checks and package: `src/molgap/closure_prep.py`); frozen family route on git branch `archive` (`gptrans_t/2` only) |
| `platforms/ims/check_queue.py`, `platforms/kaggle/dashboard.py` | Independent IMS queue and Kaggle quota collectors. IMS filters public snapshots before serving. |
| `platforms/dashboard_core.py`, `platforms/dashboard/en.json` | Shared HTTP view, language catalog and atomic snapshots. A stale snapshot describes the last collection. Check the scheduler before acting. |

### Model Registry, Active Backbones & Shared Training
| Path | Owns |
|---|---|
| `src/molgap/model_families/`, `src/molgap/experiment_catalog.py`, `src/molgap/experiment_execution.py` | One data-only contract file per family, their discovery, worker dispatch |
| `src/molgap/gptrans.py`, `src/molgap/gptrans_bond_local.py`, `src/molgap/pcqm_gptrans_v4.py`, `src/molgap/gptrans_execution_*.py` | GPTrans-T node/pair core, true-bond residual addon, V4 100K reference, accelerated backend |
| `src/molgap/family_training_*.py`, `src/molgap/training/`, `src/molgap/data/`, `src/molgap/models/` | Shared K1/GPTrans training loop/state/loaders/policy, packed fixed records, model substrate |
| `src/molgap/training_logging.py`, `src/molgap/model_substrate.py`, `src/molgap/source_dependencies.py` | Frozen training log cadence ([family core](docs/operations/FAMILY_TRAINING_CORE.md#code-owners)), addon slots, AST source closure |

### Research Memory (RML), Acceptance & V5 Governance
| Path | Owns |
|---|---|
| `src/molgap/research_memory/` | RML compiler & CLI ([RML_INTERFACES.md](docs/operations/RML_INTERFACES.md)): `cli.py`, `schemas.py` (`TRAJECTORY_OUTCOMES`, `FAILURE_MODES`, closure facts), `cards.py`, `saved_analysis.py`, `validate.py` |
| `src/molgap/experiment_terminal_staging.py`, `src/molgap/experiment_run_acceptance.py`, `src/molgap/experiment_attribution.py` | `draft-closure`, `data_open_evidence` / role-audit drafting (`unobserved_earlier_invocation`), strict acceptance & `INCONCLUSIVE`-only runtime-drift closure, attribution |
| `src/molgap/v5_common.py`, `src/molgap/comparison_readiness.py`, `src/molgap/screen_policy.py`, `src/molgap/evidence_pointers.py` | V5 evidence envelopes, strict comparison / replay-pool eligibility under drift, SHA pointers |
| `src/molgap/common/`, `src/molgap/compat/` | Cross-host identity/IO/path/spec/transport helpers and lazy legacy import aliases |

### Public Inference & Production (Track A)
| Path | Owns |
|---|---|
| `src/molgap/inference.py`, `src/molgap/__init__.py` | Public lazy inference API (`load_repaired_2m_2d`, `load_hybrid`, `load_routed_dual_gps_hybrid`, batch predictors) |
| `src/molgap/constants.py` | Repository paths, stage roots, hyperparameters, authoritative model registry |
| `src/molgap/graphs.py`, `src/molgap/gps.py`, `src/molgap/schnet.py`, `src/molgap/fusion.py` | SMILES-to-2D/3D PyG graphs (ETKDG), core encoders, `FusionHead` |

> Note: Recommended registry keys live only in `CURRENT_STATE.md`; `artifact_retained: False` entries are provenance-only and cannot be loaded.

## Tree & Asset Map

| Path | Owns | Entry point |
|---|---|---|
| `production/` | Shipping pipeline in data-flow order (`01_acquire`..`07_database`) | `production/README.md` |
| `experiments/` | One directory per open or closed scientific question | `experiments/README.md` |
| `platforms/` | Compute adapters, remote boundaries, dashboards, records | `platforms/README.md` |
| `research_memory/` | RML schemas, policies, generated derived indexes (`families.md`) | `research_memory/README.md` |
| `data/raw/`, `data/cache/`, `models/README.md` | Raw source tables, regenerable caches, checkpoint asset map | `models/README.md` |

## Specialized & Legacy Modules (`src/molgap/`)

- **PCQM data & Route B:** `pcqm_graph_inputs.py` (kept for canonical RML bindings; Sep-2026 full runners live on `origin/archive`).
- **QM9 & conformer screens:** `pubchemqc.py`.
- **Fusion, routing, data repair & reporting:** `multi2d_router_fusion.py`, `router.py`, `distillation.py`, `retention.py`, `model_reporting.py`, `inference_benchmark.py`, `utils.py`, `tensornet.py`.
- **V4 & packaging internals:** `v4_runtime.py`, `v4_bundle.py`, `experiment_package.py`, `experiment_preflight.py`, `experiment_launch.py`, `experiment_prospective.py`, `experiment_terminal.py`, `experiment_family_workflow.py`, `experiment_qualification.py`, `experiment_family_artifacts.py`, `experiment_source_inventory.py`, `training_reproducibility.py`.
