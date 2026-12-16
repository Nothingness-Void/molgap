# Protocol: does the shared M2 start limit how different C1 members are?

Status: PREPARED 2026-12-16. Nothing trained, nothing queued. Local RTX 5060, seed 42.
No tail row (3,250,000 and above), official valid or test row is read. Inference is pure 2D. workers = 0.

## Question

C1 has two stages: a frozen front predicts pair distances and a back predicts the gap. Every C1 back so far starts
from one pretrained denoiser, M2. Does that shared start limit how much two C1 members differ?

## Arms

- M2' (job 1, `train_m2_seed43.py`): the accepted M2_sigma015 recipe (`stage2_train.py`, `train_config.json` seed 42,
  50 passes, 500,000 rows, batch 256, FP32) with one change: the backbone init seed is 43, not the hard-coded 42.
  Heads, DistanceInput, batch order, dropout and noise do not change.
- C1' (job 2, `train_c1_seed43.py`): the recipe of the `c1@fine` back (`exrbf_train.py` arm C1_exrbf_frozen, frozen
  M1_molmean front, seed 42, 20 passes) with the M2' final EMA as the only change. Like `c1@fine`, it is scored
  behind the fine front (through ACC-1's `predict_members.py`).
- Control (no GPU): the stored predictions `c1@fine_s43`.

## Gate (dev rows [501000, 550000), equal-weight pairs, `block_bootstrap_widest`; `score_gate.py`)

- G1: MAE(c1@fine + C1') <= MAE(c1@fine + c1@fine_s43) - 1.0 meV, and the 95% CI of the paired difference is below 0.
  The control pair is 90.430 meV.
- G2: residual correlation(c1@fine, C1') <= 0.93.
- PASS needs G1 and G2.
- End the line if correlation >= 0.945, or pair gain < 1.0 meV, or the CI crosses 0: "shared M2 init is not the
  bottleneck".
- One case is in neither rule (gain >= 1.0, CI below 0, correlation between 0.93 and 0.945): it reads NOT_PASS.
- Report only: E4 + C1' against E4 + c1@fine_s43 (E4 = c1@fine, d3full_s42@m1_molmean, u1_unified,
  s3_smallA_bigB), and c1@fine + the C1-on-fine seed 43 back.

## Limits of the design, found while preparing (the gate above is unchanged)

1. The control is not "same start, other batch order". `c1@fine` and `c1@fine_s43` use the same back file
   (sha256 845b624a...). Only the fine front differs (seed 43). So the control measures front diversity, and an END
   verdict compares a back change with a front change. It does not by itself clear the shared M2 start.
2. For scale: backs that share M2 and differ only in the run seed (batch order, dropout; C1 trained on the fine
   front, seeds 42 to 45) have residual correlation 0.991 to 0.992. `c1@fine` with the seed-43 one of them gives
   0.983 and 90.458 meV.
3. The old M2 and C1 ran on Kaggle T4; M2' and C1' run on the RTX 5060 with torch 2.7.1. GPU kernels are not
   deterministic. Part of any difference is not due to the init seed.

## Job guards

- A checkpoint every pass; the same command resumes.
- No start with less than 4 GB of VRAM free (exit 3).
- After 2 passes, a clean stop when a pass took over 420 s or reserved VRAM is over 7.5 GB (exit 4).
- Abort when host RAM use is above 85%.
- Exit codes: 0 done, 2 paused, 3 not started, 4 guard stop, other = failure.

## Queue commands (PowerShell; not run)

```powershell
$py = 'D:/文档/molgap/.venv/Scripts/python.exe'; $sched = 'D:/文档/molgap/platforms/local/local_sched.py'
$wt = 'D:/molgap-worktrees/pcqm_c1_indep_m2_500k_20261216'; $exp = 'experiments/pcqm_c1_indep_m2_500k_20261216'
$root = 'D:/molgap-artifacts/local500k/c1_indep_m2_500k_s42'
$job1 = & $py -X utf8 $sched submit --label c1indep-m2 --gpu --cpus 2 --priority 0 --est-min 240 --retries 1 --cwd $wt -- python -X utf8 platforms/local/run.py --profile D:/molgap-machine-profile.json --script $exp/train_m2_seed43.py -- --out $root/m2
& $py -X utf8 $sched submit --label c1indep-c1 --gpu --cpus 2 --priority 0 --est-min 120 --retries 1 --cwd $wt --after $job1 -- python -X utf8 platforms/local/run.py --profile D:/molgap-machine-profile.json --script $exp/train_c1_seed43.py -- --root $root
```

Job 2 fails at once if job 1 does not end with 0 (also on pause or guard stop). Then submit both again: job 1
resumes from its last pass. If job 2 fails only in the predictor (it needs 4 GB of free host RAM), submit job 2 again:
training is not repeated. `--retries` covers a reboot, not a non-zero exit.
Times are estimates; no M2 pass has been timed on the 5060.
The result is `<root>/result.json`.
