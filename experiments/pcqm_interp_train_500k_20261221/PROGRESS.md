# PROGRESS
- 12-21: worktree D:/molgap-worktrees/interp-train-20261221, branch codex/exp/pcqm_interp_train_500k_20261221 (from molgap-desktop 910f9c2d9).
- protocol.md, interp_train.py, score_interp.py committed before any run; RML plan registered next.
- RML plan registered (T-pcqm-interp-train-500k-20261221, policy, derived rebuilt, check --frozen passes) before any run.
- Opus review before running: no blocking findings.
- Smoke (job 1221-011819-interp-train-smoke, 4096 train rows, 512 dev rows, 3 passes, pause exit 2 then resume exit 0): q frequencies per pass mean 0.14-0.15, one 0.09-0.10, mid 0.10 (as drawn); dev uses q=0; weight hashes and source hashes equal the s42 control record (M1 c5b2b06d, M2 460698c2); peak VRAM 2.2 GB (card 3.5 GB), 2.4-4.8 s per 4096 rows, so about 300 s/pass at 500K: about 1.7 h for 20 passes. Scorer self-test (control copied as arm): both seeds delta 0, reproduces 91.490 / 91.547.
- 12-21 10:21: s42 queued as local_sched job 1221-012057-interp-train-s42 (est 110 min, retries 1). The same command resumes it. Out D:/molgap-artifacts/interp-train-20261221/s42.
- Next: when DONE, `python experiments/pcqm_interp_train_500k_20261221/score_interp.py --seeds 42` (CPU). If delta(42) <= -1.0 meV submit s43 (same command with the s43 M1/M2 from polar-h-replicate-20261216/out/s43/.../heavy/B and /A, --init-seed 43, --out .../s43); else close as NULL, s43 not run. Then `--seeds 42 43`, decision.md, closure.
- 12-21: s42 done (job 1221-012057-interp-train-s42, 1.70 h): delta -0.403 [-0.594, -0.224], NULL by early-stop; s43 NOT run. decision.md, RML terminal registered (NEGATIVE_UNDER_CONTRACT, below_gate).
