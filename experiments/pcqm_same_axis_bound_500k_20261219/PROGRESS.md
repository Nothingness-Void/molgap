# PROGRESS
- Worktree D:/molgap-worktrees/same-axis-bound-20261219, branch codex/exp/pcqm_same_axis_bound_500k_20261219.
- protocol.md frozen and committed first (3c6bdbd09), before any GPU number or bound existed.
- CPU prep (sab_common.py, prep.py): TRAIN_A done (20,000 rows, 19,999 RDKit-consistent, 17,447 with candidate pairs); TRAIN_B and DEV_FULL running.
- Smoke (jobs 1219-175916-sab-smoke, 1219-180035-sab-smoke2, 600 rows, coverage counts only) passed checks; protocol addendum 1 (same_sym) committed 06ba7f375. Full job submitted.
- Full job 1219-180110-sab-full (TRAIN_A 52 s, TRAIN_B 102 s, DEV 234 s; peak VRAM 0.36 GB). analyze.py: harness check passed (max |diff| 4.3e-6 eV vs oracle-bands C1_P; MAE 91.6757); verdict STOP_BOUND_BELOW_1MEV
  (TRAIN_A 0.106, TRAIN_B 0.139 meV). result.json, decision.md written; evidence/bound_*.npz force-added (gitignored by default).
- RML registered 2026-12-19 after the run (NO_TRAIN, T-pcqm-same-axis-bound-500k-20261219): plan.json, closure_in/, rml/, rml_closure/, evidence_tracked/result_snapshot.json, policy under research_memory/policies; check --frozen passes.
