# Distilling independent-M2 back ends into one C1, 500K (frozen 2026-12-22, before any result)

Reason: on dev rows [501000,550000), two back ends from different M2 inits gain -1.79 meV (same M2: -0.31); four gain -2.8.
Question: can one C1 (student: M2 init seed 43) absorb the gain of the other three (M2 seeds 42, 44, 45; C1 B runs, same M1)?

Step 0 (forward only, this folder's cache_teachers.py): teacher predictions, K=1, on train rows [0,500000), the dev block
[500000,550000) as a reproduction check, and 500,000 unseen training rows (shards 13,18,...,58). Unseen-row labels are read
only for this diagnostic, never for training.
  Check: dev predictions reproduce each teacher's stored k1_single (mean |diff| <= 1 meV), else stop.
  Kill line for the in-fit lane: 3-teacher ensemble gain over the mean single teacher on train rows < 1/3 of that gain on dev.
Step 1 (only after step 0 and an opus ruling; registered separately before the push): lane A gap target 0.5 y + 0.5 teacher
mean on [0,500K); lane B adds one unseen-molecule batch per step with the teacher mean as target (no true labels).
Control m2s43 B (same C1 seed). delta <= -1.0 meV with 95 % upper < 0 -> replicate; delta > -0.4 -> drop.

Limits: teachers are sunk cost only in this test; a recipe that needs new teachers pays for them. The existing full-scale
3-member ensemble is itself above 79 meV, so distilling it alone does not reach the goal. 500K differences between M2
inits may shrink at 3.25M rows.

## Step 1 (frozen 2026-12-22 after step 0, before any step-1 result)

Step 0 (report in D:/molgap-artifacts/c1-indep-distill-20261222/step0/report.json): 3-teacher ensemble gain train -2.64,
dev -2.40, unseen -2.75 meV; the teachers' train-row disagreement survives fitting, so the in-fit lane is kept.
Lanes (distill_chain.py): train gap target (1-W) label + W teacher mean, W = 0.5 (half) and 1.0 (full); C1 20 passes,
seed 42, student M2 seed 43, frozen M1, Kaggle T4x2. Control stored m2s43 B. score.py rules: delta <= -1.0 with 95 % upper
< 0 -> replicate on another student M2; delta > -0.4 -> drop; else not resolved.
Lane B (unseen molecules) is deferred: full scale has no spare labelled-free training rows.
