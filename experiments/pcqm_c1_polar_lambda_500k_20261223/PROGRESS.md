# Progress

- 12-23 20:25 JST: pushed `nothingnessvoid/molgap-c1-polar-lambda-500k` v1 from `4e5645122` (wall cap 3.1 h, quota
  before the push 3.24 h). Private input `nothingnessvoid/molgap-polar-m1-500k-v1` v1 (the two M1 files).
- Queued until about 20:47 JST. Log read 21:08: both lanes `C1_POLAR_LAMBDA ... 0.1`, `FAST_BACKBONE compile`, both
  `POLAR_H_CHECK` exact, no traceback. Pass 1 (with compile) 846 / 821 s, pass 2 340 / 334 s (seed 43 / 44).
  Projected about 2.0 h of passes; kernel ends about 22:55 JST (estimate), inside the 3.1 h cap.
- Log: `platforms/kaggle/check_logs.py nothingnessvoid/molgap-c1-polar-lambda-500k --all --tail 20000`
  (set `PYTHONIOENCODING=utf-8`).
- Then: `pair.py retrieve experiments/pcqm_c1_polar_lambda_500k_20261223/pair.json --destination
  D:/molgap-artifacts/c1-polar-lambda-20261223/retrieved`; `score.py --step judge --retrieved <that> --out result.json`;
  decision.md; close.
- If a lane paused or failed: do not push again before the 12-26 09:00 JST refresh. Then add
  `"kernel": "nothingnessvoid/molgap-c1-polar-lambda-500k"` to `resume` in both arm.json, commit, `pair.py push
  --execute`.

## Local work, 2026-12-23 night (addendum 1)

Frozen front swap (`result_swap.json`, job `1223-212937-c1lam-front-swap`): verdict `PARTLY_OR_UNCLEAR`; A and C reproduced
the stored dev MAE within 0.001 meV. Dev MAE (meV); d1 = B - A, d2 = C - D, q = (d1 + d2) / 2, G = C - A.

| seed | A polar C1 + full | B polar C1 + half | C stack C1 + half | D stack C1 + full | d1 | d2 | q | G |
|---|---|---|---|---|---|---|---|---|
| 43 | 89.753 | 91.564 | 91.584 | 90.963 | 1.81 | 0.62 | 1.22 | 1.83 |
| 44 | 91.001 | 91.361 | 91.464 | 92.066 | 0.36 | -0.60 | -0.12 | 0.46 |

Means: q 0.55 [-0.11, 1.18], mismatch 0.54 [0.32, 0.77], G 1.15 [0.47, 1.78]. The seeds disagree: the front accounts for
much of the gap on seed 43 and none on seed 44; it is not shown either way that the half front lost the 1.15 meV.
Post hoc: behind the half front the polar C1 and the stack C1 score about the same (B near C on both seeds).

Seeds 45 / 46 (results pending):
- Compiled by inductor in the triton venv (probe `1223-212944-c1lam-probe`). TF32 is off (`fast_run.py` enables it only
  with `--tf32`, not passed), so the run is true FP32.
- M1 / M2 weight hashes of both seeds equal the stored polar C1 records; norm, data, source and trainer hashes checked
  for seed 45.
- Jobs: seed 45 `1223-213452-c1lam-s45` (164 s per pass, end about 22:33 JST); seed 46 `1223-215027-c1lam-s46` after it
  (end about 23:32 JST). Seed 46 runs through `D:/molgap-artifacts/c1-polar-lambda-20261223/seed46_until.py`, which only
  turns a clock deadline into `--wall-seconds` (pause 00:10, forced exit 00:19). If seed 45 pauses or fails, seed 46
  fails without starting (`--after`).
- Resume a paused seed: submit the same `fast_run.py --compile -- c1_local.py --seed S ... --out
  D:/molgap-artifacts/c1-polar-lambda-20261223/local/polar-sS` command through `local_sched.py` again.
- Score: `python experiments/pcqm_c1_polar_lambda_500k_20261223/score_local.py --local
  D:/molgap-artifacts/c1-polar-lambda-20261223/local --out result_local.json`; add `--retrieved <Kaggle retrieve folder>`
  for the four-seed secondary number.
