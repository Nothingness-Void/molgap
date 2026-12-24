# Progress

- 12-24 02:3x JST: `smoke.py cpu` passed (1,000 train rows): T1-T4 targets from polar batches equal the heavy-topology
  ones, 1,287 overlay H matched by parent (largest position difference 0.0079 A), CE equal to the polar front's,
  16 / 16 head tensors with gradient, strict export. `score.py --step check`: comparator 89.464 / 89.740, M1 / M2 files
  and weights match. Engine source equals the stored polar M1's after line-ending normalization.
- 12-24 02:41 JST: queued at priority 3, behind the `hreg` control (no dependency on it):
  `1224-024120-phreg-smoke` -> `1224-024120-phreg-front-s45` -> `1224-024121-phreg-c1-s45` ->
  `1224-024121-phreg-front-s46` -> `1224-024122-phreg-c1-s46` (each `--after` the one before). The GPU smoke has
  **not** run yet.
- Estimates, not measured: smoke 10 min, front 100 min (control heavy front passes 142 s, polar adds nodes), C1 60 min;
  about 5.5 h of card time, finishing about 13:00 JST if the control ends about 07:30 and the card stays free.
- A job stopped by a limit fails the jobs after it. Each stage resumes from its `last_checkpoint.pt`: submit the same
  command again (job record: `D:/molgap-artifacts/sched/jobs/<id>.json`, field `cmd`), then the later ones.
- Score once, after both seeds (from this worktree): `D:/文档/molgap/.venv/Scripts/python.exe
  experiments/pcqm_front_polar_hreg_500k_20261224/score.py --step judge --runs
  D:/molgap-artifacts/front-polar-hreg-500k-20261224/runs --out
  experiments/pcqm_front_polar_hreg_500k_20261224/result.json`
- Branch base: `codex/exp/pcqm_front_hreg_500k_20261224` (7de90c33d), whose head / store / export code is imported.
- The trajectory pins `0ec6c9152`; the code that runs is `279f0fc28`. The one change is the `c1.py` front-identity
  lookup, made before any job started (a CPU dry run then accepted the right front and refused a wrong seed and the
  stored polar front).
- Until both fronts finish, do not edit `polar_hreg_front.py`, `hreg_front.py` or `train_m1_full_ims.py` in this
  worktree (their hashes are in the front's identity, so a resume would refuse) and keep the worktree in place.
- 12-24: all five jobs DONE (rc 0, no preemption). Scored once: NOT_ADOPTED (`decision.md`). Closed.
