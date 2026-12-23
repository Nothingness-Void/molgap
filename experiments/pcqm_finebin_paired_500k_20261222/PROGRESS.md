# PROGRESS
- 12-22: worktree D:/molgap-worktrees/finebin-paired-20261222, branch codex/exp/pcqm_finebin_paired_500k_20261222 (from molgap-desktop 4bd560d0f).
- Checked: checkpoint, data and trainer hashes equal the 253-bin records (smoke record and the stored seed 43 control). Disk free 95 GB; each run needs under 1 GB.
- First smoke failed: today's backbone constructor needs an init seed. Fixed as in earlier runs with `polar_chain.patch`, seed 42; both checkpoints overwrite these weights.
- Smoke (25,600 rows, 3 passes): 14.6 s per pass, card 3.7 GB used, host RSS 2.6 GB. Estimate: about 300 s per pass at 500K, 1.7 h per seed, 3.4 h in total.
- Outputs: D:/molgap-artifacts/finebin-paired-20261222/s44 and s45. The same command resumes.
- Next: when both are DONE run `score_pairs.py`, then decision.md, the Z3 update in the newarch-research worktree, and closure.

- 2026-12-22 20:50: seeds 44,45 finished and scored: PASS (mean -1.322). Formal closure package still to do.
