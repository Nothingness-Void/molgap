# PROGRESS
- 12-21: worktree D:/molgap-worktrees/dup-floor-train-20261221, branch codex/exp/pcqm_dup_floor_train_rows_20261221 (from molgap-desktop 201f22e0b).
- protocol.md and dupfloor.py committed before any group was computed.
- Plan registered (RML T-pcqm-dup-floor-train-rows-20261221, policy, derived rebuilt, check --frozen passes) before any run. Block-wise reader (implementation only, 591a2642e). Opus review skipped: no Kaggle/IMS submission, CPU measurement only.
- Run done 12-21: keys 110 s (4 workers), analyze 17 s. Verdict NOISE_FLOOR_CONFIRMED (ratio 0.70 / 0.73 vs all-dev C1; 0.46 / 0.55 vs duplicate-dev C1). decision.md written; closure: legacy-terminal + terminal-pipeline (MOLGAP_CLOSURE_CLEAN_TIER1=0), check --frozen passes. evidence/keys_*.npz regenerable (dupfloor.py keys), not committed.
- Key files (keys_XX.npz, logs) moved to D:/molgap-artifacts/dup-floor-train-20261221/ (regenerable: dupfloor.py keys then analyze). Closure gate close_experiment_gate.py --no-reclaim exits ok.
