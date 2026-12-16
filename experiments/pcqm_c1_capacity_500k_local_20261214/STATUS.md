# Status

## Closed (2026-12-16)

- RML: s42 `POSITIVE_BELOW_GATE`, s43 `POSITIVE_UNDER_CONTRACT`, NCL `NO_TRAIN`. Attribution: `decision.md`; NCL: `NEXT_EXPERIMENT_DESIGN.md` section 6.
- Do not adopt the big back end; no full scale on capacity. The full-scale trajectory is closed `NO_TRAIN` on its own branch.
- Still open: merge, `CURRENT_STATE.md`, worktree removal (kept: the next experiment reuses the trainer), vault refresh.
- Checkpoints, predictions and train logs stay under `D:/molgap-artifacts/local500k/`.

Run of 2026-12-14 19:22:54 JST (launched with `--accum 2`, see Launch record). Question and gate: `protocol.md`. Proof numbers: `verification.json`.

- Trajectory: `T-pcqm-c1-capacity-500k-local-20261214-s42` (`rml/trajectory.json`), published before any GPU step. It came from `research_memory plan` (as the sibling full-scale experiment did), not `plan-prospective`: a spec v2 only accepts the registered GPT-T and K1 families with frozen recipes, and this candidate back is not registered.
- Front: `D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt`, sha256 `cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f`.
- Chain proof (12,800 rows, 2 passes per arm): pause and resume, both arms, scorer, memory probe all work.
- Measured at batch 256: big 228 ms/step, peak 4.39 GB allocated / 4.70 GB reserved; control 131 ms/step, 2.35 / 2.47 GB. Projected whole chain about 4.2 h (big 2.65 h, control 1.53 h); allow 15% for sustained load.
- Batch decision: big fits at batch 256 (card used peaked at 6.55 GB with the desktop at about 2.4 GB), so no accumulation by the stated rule. Margin note: desktop apps hold 2.4-3.8 GB of the card; above about 2.9 GB desktop use the 7.6 GB watchdog would stop the run (it resumes from the last pass). Fallback `--accum 2` (both arms, from scratch): big 254 ms/step, 2.47 GB reserved; control 206 ms/step; about 5.0 h.
- Launch (from the worktree root; rerun the same command to resume). `MOLGAP_GPU_FREE_MIB=4500` lets the lock ignore the desktop's own card use; real GPU jobs still block it:

```
MOLGAP_GPU_FREE_MIB=4500 D:/文档/molgap/.venv/Scripts/python.exe platforms/local/gpu_lock.py run --label c1cap500k-local --wait-min 600 -- D:/文档/molgap/.venv/Scripts/python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/train_chain.py -- --root D:/molgap-artifacts/local500k/c1_capacity_500k_s42
```

- On start, record PID and expected finish here. Proof outputs: `D:/molgap-artifacts/local500k/proof_*` (own scratch; delete at closure).

## Launch record (2026-12-14)

- Started 19:22:54 JST, detached (hidden window). Lock wrapper PID 55932 (launcher) / 48516 (lock holder, `gpu_lock.py`); trainer chain PID 52432 (`run.py` then `train_chain.py`, then one child per arm). Lock acquired 19:23:05. Log: `D:/molgap-artifacts/local500k/c1_capacity_500k_s42/launch.log` (+ `launch.err.log`).
- Decision: `--accum 2` for both arms (planner). Reason: desktop apps hold 2.4-3.8 GB of the card; batch 256 for the big arm could trip the 7.6 GB watchdog overnight. Accum 2 is loss-equivalent (no BatchNorm), costs about 5.0 h instead of 4.2 h.
- First check (big arm, pass 1 of 20): 458 s train + 23 s eval = 482 s/pass, about 235 ms per optimizer step (1,953 steps of batch 256). Peak allocated 2.38 GB, card used 4.3 GB (4.9 GB seen by nvidia-smi incl. desktop), host RSS 2.75 GB, host free RAM about 9.4 GB. Dev K1 MAE after pass 1: 177.5 meV.
- Expected finish: big arm about 2.7 h (about 22:05 JST), control arm about 2.3-2.6 h, scorer after that. Whole chain about 00:25 JST, allow up to 01:10 JST for sustained load.
- Resume (pause or crash; arms resume from the last pass): rerun the exact same command, now with the extra flag:

```
MOLGAP_GPU_FREE_MIB=4500 D:/文档/molgap/.venv/Scripts/python.exe platforms/local/gpu_lock.py run --label c1cap500k-local --wait-min 600 -- D:/文档/molgap/.venv/Scripts/python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/train_chain.py -- --root D:/molgap-artifacts/local500k/c1_capacity_500k_s42 --accum 2
```

- Limits: no tail, no official valid, workers=0.

## Train-vs-dev reading (2026-12-14 21:30 JST)

- Pre-registered before either arm finished and before any gate score: `protocol.md`, last addendum. Scorer: `score_fit_slice.py` (CPU only, `CUDA_VISIBLE_DEVICES=-1`, 2 threads, no `gpu_lock`). It scores the final EMA of each arm on train rows [0, 49000) and writes `train_slice.json` and `reading.json` into the chain root.
- Proof (2026-12-14 21:2x JST): the chain-proof folders from the earlier proof no longer exist, so the proof root `D:/molgap-artifacts/local500k/proof_train_slice_cpu` was built from the live big arm (EMA weights of its pass-14 checkpoint, read only) plus a random-init control. Numbers are not results. Command (from the worktree root, `CUDA_VISIBLE_DEVICES=-1`): `python -X utf8 platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/score_fit_slice.py -- --root D:/molgap-artifacts/local500k/proof_train_slice_cpu --rows 256 --no-gate` (also run once without `--no-gate` against a fake NULL `result.json` to check the gate path).
- Proof output, 256 train rows: big (pass-14 EMA) 65.10 meV, control (random init) 1058.99 meV; wall time 21.4 s for the whole run (data load plus both arms; scoring 2.6 s big, 1.7 s control per 256 rows). Estimate for 49,000 rows (192 batches): big about 500 s, control about 330 s, plus about 15 s of loading, so about 14 min on 2 threads.
- Waiter launched 2026-12-14 21:27 JST, hidden window, CPU only: PID 51944 (launcher; children 43408, 46068, 49384 do the work), command `... run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/score_fit_slice.py -- --wait --root D:/molgap-artifacts/local500k/c1_capacity_500k_s42`, log `train_slice.log` (+ `train_slice.err.log`) in the chain root. It polls every 300 s (max 8 h) for both `completion.json` files and `result.json`, then scores. If it dies, rerun the same command with `--wait` dropped (or kept). Delete `proof_train_slice_cpu` at closure.
- 2026-12-14 (relaunch): the old waiter (PIDs 51944/43408/46068/49384) was stopped because "train_[\w]*\.py" in the gpu_lock markers matched `score_train_slice.py` and made the card look busy to other sessions. Script renamed to `score_fit_slice.py` (output names unchanged). New waiter launched, CPU only, hidden, not through gpu_lock: launcher PID 19396 (children 18380, 56452, 53836), logs `fit_slice.log` / `fit_slice.err.log` in the chain root; same command with the new script name. `gpu_lock.py status` now lists only the training chain.

## Seed 43 pair (2026-12-15)

- Trigger: seed 42 gave BELOW_GATE (big - control -1.434 meV, CI [-2.739, -0.056]); protocol Next says seed 43 for both arms, same recipe, same frozen M1 front, both from scratch.
- Code: `train_chain.py` and `train_c1_arm.py` had no seed flag (seed came only from the exrbf `train_config.json`). Added `--seed` (default unchanged = 42; commit 9e066eb61); `score_c1_capacity.py --seed` only labels the question text. Nothing else in the recipe changed.
- Trajectory `T-pcqm-c1-capacity-500k-local-20261214-s43` (`rml_s43/trajectory.json`, spec `plan_s43.json`, parent = s42 trajectory) published with `research_memory plan` + `rebuild` before any GPU step (commit 071e344d6).
- Attempt 1 (01:21 JST) did NOT run: the big arm died at start with `MemoryError: Watchdog: host RAM 90.9% > 85.0%` (log: `D:/molgap-artifacts/local500k/c1_capacity_500k_s43/launch.err.log`). Cause: another program (`yysls`, about 10.4 GB RAM, card used about 5.5 GB before our job) holds the machine; free RAM 1.7 of 31 GB. No weights were written (only `probe_largest.json`). The CPU waiter I started was stopped (nothing to wait for). Nothing of anyone else's was stopped.
- Start when host RAM use is below about 70% and the card shows at most about 3.8 GB used. Launch (from the worktree root, detached; rerun the same command to resume):

```
MOLGAP_GPU_FREE_MIB=4500 D:/文档/molgap/.venv/Scripts/python.exe platforms/local/gpu_lock.py run --label c1cap500k-local-s43 --wait-min 600 -- D:/文档/molgap/.venv/Scripts/python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/train_chain.py -- --root D:/molgap-artifacts/local500k/c1_capacity_500k_s43 --accum 2 --seed 43
```

- CPU waiter (after the chain starts; `CUDA_VISIBLE_DEVICES=-1`, no gpu_lock): same pattern as seed 42, `... run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/score_fit_slice.py -- --wait --root D:/molgap-artifacts/local500k/c1_capacity_500k_s43`.
- Expected: about 5 h once running. Limits: no tail, no official valid, workers=0. s43 gate rule: PASS needs the two-seed mean <= -1.0 meV and both seeds negative (`protocol.md`).

## Seed 43 launch 2 (2026-12-15 13:54 JST)

- Attempt 1 was stopped by the host-RAM watchdog (above). RAM was 58% used and the card 1.6 GB at relaunch. Same command, same flags (`--accum 2 --seed 43`), root `D:/molgap-artifacts/local500k/c1_capacity_500k_s43`; logs `launch2.log` / `launch2.err.log`. Chain launcher PID 26532; CPU waiter (`score_fit_slice.py --wait`, no gpu_lock) PID 24004, log `fit_slice2.log`.
- Big arm pass 1: 480 s train + 23 s eval, dev K1 MAE 175.76 meV (seed 42 pass 1: 177.48). Expected finish about 19:00 JST. Resume: rerun the same command.

## Result (2026-12-16 01:33 JST)

Seed 43 done: delta -2.180 [-3.516, -0.959], PASS. Two-seed mean -1.807, both negative: overall PASS. See decision.md. Next: ensemble-member test on CPU; full scale needs the user.

## NCL pair (J0 plain joint pair, JN NCL pair) - built 2026-12-16, not started

- Design and gate: `NEXT_EXPERIMENT_DESIGN.md`. Trajectory `T-pcqm-c1-capacity-500k-local-20261214-ncl` (`rml_ncl/`, spec `plan_ncl.json`, lam 0.25, shared backbone seed) is published but OUT OF DATE and not launchable. `NEXT_EXPERIMENT_DESIGN.md` section 5 explains: each member's init seed now seeds its backbone too (fixed), and lam is OPEN (the rule gave 1.0 and the JN smoke diverged; 0.25 is inert). Do not launch until the coordinator decides lam or a bounded term, then publish a v2 trajectory.
- Code: `train_ncl_pair.py` (two control C1 backs, one loop, `--lam`), `train_ncl_chain.py` (J0 lam 0, JN `--lam`, member predictions, G1/G2 scorer), extensions in `c1cap_predict_members.py` (`--pair`) and `c1cap_ensemble_score.py` (`--ncl`). `--help` of each script has the details.
- Launch, once lam is decided (from the worktree root; rerun the same command to resume; exit code 2 = paused; do not start before review):

```
MOLGAP_GPU_FREE_MIB=4500 D:/文档/molgap/.venv/Scripts/python.exe platforms/local/gpu_lock.py run --label ncl-pair-500k --wait-min 600 -- D:/文档/molgap/.venv/Scripts/python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/train_ncl_chain.py -- --root D:/molgap-artifacts/local500k/c1_ncl_pair_500k_s42 --accum 2 --lam <OPEN>
```

- Local checks (2026-12-16, scratch deleted): 5,886,945 params per member; one-member lam 0 run equals `train_c1_arm.py` (pass-1 train gap L1 0.7916776 vs 0.7916777, dev MAE 535.2541 vs 535.2542 meV; 30 steps); pause (exit 2) and resume, both arms, member predictions (MAE reproduced within 0.003 meV, one smoke member 0.017 meV at 700 meV MAE) and the G1/G2 scorer ran end to end on 7,680 rows; NCL changes loss by -0.0077 (= lam x spread) and member gradient by 1.7% on the same batch.
- Why `--accum 2`: both members' graphs live at once. Largest batch peak 4.63 GB allocated (4.74 reserved) at accum 1, card used 6.8-7.1 GB with a 1.9 GB desktop, so the 7.6 GB watchdog would trip when the desktop holds 2.4-3.8 GB. Accum 2: 2.50 GB allocated, card used 4.0 GB. Speed per optimizer step (30-step smoke): accum 1 223-297 ms, accum 2 307-313 ms (single control C1: 160-175 ms). Projection at accum 2: about 310 ms x 1953 steps + 46 s dev eval = about 650 s per pass, about 3.6 h per arm, about 7.3 h for both.
- Result: `<root>/ncl_result.json` (G1, G2, verdict, residual correlations); per-pass monitor log `<root>/J0/train_log.jsonl`, `<root>/JN/train_log.jsonl`. Replication, only after PASS: add `--init-seeds 44 45 --seed 44` with root `..._s44`.
- Limits: train rows [0, 500000), dev rows [501000, 550000); no tail, no official valid or test; workers=0; no push.
