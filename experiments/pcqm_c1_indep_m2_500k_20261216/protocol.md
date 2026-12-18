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
- Control (no GPU): four C1 backs trained from the accepted M2 behind the fine front, seeds 42 to 45
  (`stage1-ceiling-push-20261211`, same `m2_init_sha256` as the production back).

## Gate (dev rows [501000, 550000), equal-weight pairs, `block_bootstrap_widest`; `score_gate.py`)

- G1: |error| of (c1@fine + C1') minus the mean over the four pairs (c1@fine + control back) <= -1.0 meV, and the
  95% CI upper end of that difference is below 0. Mean control pair: 90.357 meV.
- G2: residual correlation(c1@fine, C1') <= mean of the four control correlations (0.984) - 0.015 = 0.969.
- Validity first: the C1' single-model MAE must lie within 1.5 meV of the mean single MAE of the four control backs
  (90.86 meV). Outside it the run is INVALID, not a negative: a weak M2' would fail G1 for quality, not diversity.
- PASS needs a valid run, G1 and G2. A valid run that does not pass closes the line: a separate pretraining is not
  worth its cost.
- Report only: E4 + C1' against E4 and against E4 + the seed-42 control back.

## What is already known (measured before any run)

- Backs from the same M2 that differ only in run seed: residual correlation 0.991-0.992, pair gain 0.29-0.32 meV.
- c1@fine with each of them: correlation 0.982-0.987, gain 0.42-0.54 meV.

## Limits

1. The control backs trained behind the fine front; C1' trains on the M1 front like the production back. The
   control pairs therefore carry a training-front difference that the candidate pair does not. This makes the gate
   harder, not easier.
2. The control backs and the old M2 ran on Kaggle T4; M2' and C1' run on the RTX 5060 with torch 2.7.1. GPU kernels
   are not deterministic. Part of any difference is not due to the init seed.

## Superseded gate

The first registered gate used `c1@fine_s43` as the control. That member is the same back file as `c1@fine` behind
another front, so it was not a second back. Replaced before any GPU step; trajectory v1 never trained.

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
