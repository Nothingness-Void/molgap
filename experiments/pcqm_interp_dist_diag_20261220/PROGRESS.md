# PROGRESS
- Worktree D:/molgap-worktrees/interp-dist-20261220, branch codex/exp/pcqm_interp_dist_diag_20261220.
- protocol.md, qsweep.py, score.py committed first (819fdc6a6), before any run.
- Plan registered (f11df7728) and derived RML regenerated (aeeb9bbe3) before any run. Smoke on 512 rows (CPU, job 1220-214212-interp-smoke) finished in 27 s; it is a crash check only (its numbers were glanced at, not scored; 512 rows).
- Device: CPU (8 threads); free VRAM was about 2.0 GB (< 2.5 GB rule) and free RAM hovered at 2-3 GB (game process), so the jobs waited for RAM in the queue. Full job label interp-full.
- Full run done (CPU, resumed over 5 jobs): G0 passed (q0 and q1 reproduce the oracle to 1e-6 meV); D25/D1 = 0.42 -> PROCEED_TO_TRAINING_ARMS. decision.md, closure_in, legacy-terminal + terminal-pipeline (MOLGAP_CLOSURE_CLEAN_TIER1=0), check --frozen passes.
