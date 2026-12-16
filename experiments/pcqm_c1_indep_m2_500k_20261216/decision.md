# Decision: a separate M2 pretraining for C1 ensemble members (2026-12-17)

Verdict: **PASS** under `protocol.md`, on dev rows [501000, 550000). Accepted diagnostic; model recommendation
unchanged. Numbers: `evidence/result.json` (copy of
`D:/molgap-artifacts/local500k/c1_indep_m2_500k_s42/result.json`).

Run: local RTX 5060, one M2' (backbone init seed 43, 50 passes) and one C1' (20 passes) behind it.

| Check | Value | Rule | Pass |
|---|---|---|---|
| Valid: C1' single MAE | 90.38 meV (controls 90.86) | within 1.5 meV | yes |
| G1: pair c1@fine + C1' minus the control pairs | -1.51 meV [-2.15, -0.93] | <= -1.0, upper end < 0 | yes |
| G2: residual correlation with c1@fine | 0.952 (controls 0.982 to 0.987) | <= 0.969 | yes |

Report only: E4 + C1' against E4, -0.32 meV [-0.55, -0.09]; against E4 + the seed-42 control back, -0.25 meV
[-0.55, +0.02].

## What may and may not be claimed

One independent M2 pretraining gave a C1 member that differs more than the backs that start from the accepted M2.

Not claimed:

- That the init seed is the cause. No M2 with seed 42 was retrained on the same machine, so init seed, the noise of
  a second pretraining and the platform are not separated.
- That C1' improves E4 or the production ensemble: against E4 + the seed-42 control back the interval includes zero.
- That 90.38 against 90.86 meV shows a better single model. It is only the validity check.
- Anything about other platforms, full data or more seeds.

## Limits

- One M2' run and one C1' run; 49,000 dev rows. No tail, official valid or test row was read.
- M2' and C1' ran on the RTX 5060 (torch 2.7.1); the old M2, c1@fine and the four controls ran on Kaggle T4. The
  candidate pair carries this difference and the control pairs do not, which makes G2 easier.
- The control backs trained behind the fine front; C1' and c1@fine behind the M1 front. This makes the gate harder.
- G2 alone is weak: the c1@fine back behind another front (`c1@fine_s43`) already has residual correlation 0.959,
  with no pair gain (+0.07 meV [-0.28, +0.50]). G1 carries the result.
- `predict_dev.py` and `score_gate.py` read the acc1 worktree and the ceiling-push code by absolute path.

## Checks after the run (CPU)

- Init change reaches the backbone: `CHECK_A {"tensors": 347, "backbone": 337, "changed_by_seed_43": 213}`; seed 42
  is bit-identical to the unmodified path and the global RNG is untouched.
- Predictor reproduces the stored c1@fine: `CHECK_B`, 256 rows, identical to the ACC-1 CPU run.
- `verify_cpu.py` check C fails: it still expects the first, replaced gate (control `c1@fine_s43`, difference 0).
  The scorer reproduces that pair's 90.430 meV. The script is left as run; CHECK_A was then called on its own.
- C1' records `m2_init_sha256` 11c0b480..., the weight hash of M2'; the controls record 460698c2... (old M2).

## Deviations

- The first job 1 stopped at the 85% host-RAM watchdog; the resubmitted job resumed from its checkpoint.
- Job 2 trained C1' in full, then the predictor failed with no module `arms`: the ceiling-push worktree had been
  removed by the 2026-12-16 closeout. The protocol names low host RAM as the reason to resubmit job 2; this was
  another cause. Job 2 was submitted again with
  `PYTHONPATH=D:/文档/molgap/experiments/pcqm_stage1_ceiling_push_20261211`; that `arms.py` has sha256
  `7669e7f080768116c361c4dd0b31e4d5eb8effa9ca35fcc4ea9289e16460c448`, the value recorded in the c1@fine predictions.
  The recorded code hashes of the C1' and c1@fine predictions differ only in `acc1_common.py`, whose change adds a
  QM9 branch. No pass was trained twice.

## Trajectories

v1 (gate against `c1@fine_s43`) never trained and is closed `NO_TRAIN`. v2 is this run.

## Next

The protocol leaves the next step to the user: whether to use independent pretraining for ensemble members, and
whether to run a same-platform seed-42 M2 as a control. Neither is queued or approved.
