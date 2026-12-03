# Acceptance notes (no science here)

Science and numbers: [decision.md](decision.md). Closure records: [audit_closure/](audit_closure/). Terminal RML records for run `pcqm-demol-capacity-depth-500k-20261130-vram-s42` are under `runs/`. Run `...-depth-500k-20261130-s42` has planned records only and no terminal record; the vram run replaces it (not confirmed against a Kaggle record).

## Deviations and infrastructure notes

The desktop import (2026-12-03) ran `platforms/local/close_experiment_gate.py --experiment experiments/pcqm_demol_capacity_depth_500k_20261130 --verdict INCONCLUSIVE --branch codex/exp/demol-capacity-500k-kaggle-20261130` and it exited 1. Raw output:

```
[FAIL] evidence_metadata
    - evidence/*.json
    - train_config.json/run_spec.json/evidence/tail_eval.json (nothing to resolve)
    fix: write the experiment evidence files
[FAIL] rml_terminal
    - no finalized trajectory in trajectory_index.json for None (terminal.json missing?)
    fix: run accept_run.py --closure-input, then `rml terminal-pipeline`/`legacy-terminal` and `rml rebuild`
[PASS] git_branch_worktree
[PASS] obsidian_vault
[PASS] navigation_budget
CLOSURE GATE FAILED
```

Both failures come from the gate looking for `evidence/*.json`, `train_config.json`, `run_spec.json` and an experiment-level `terminal.json`. This experiment kept its records in `audit_closure/` and `runs/*/prospective/*/rml_finalized/`, so the gate resolved no run (`None`). `trajectory_index.json` does list both arms as finalized with outcome `POSITIVE_BELOW_GATE`, and `rml check --frozen` passes. No missing file was created. The `--verdict` flag was `INCONCLUSIVE` because no model was promoted; the recorded outcome is `POSITIVE_BELOW_GATE`.
