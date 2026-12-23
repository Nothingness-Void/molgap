# Progress

- 12-24 01:2x JST: H sidecar built (CPU, 185 s): `D:/molgap-artifacts/front-hreg-500k-20261224/h_sidecar` (10 shards,
  rows [0, 500000); shards 0 and 1 hash-equal to the full-scale rehearsal). `smoke.py cpu` passed: M2 hashes s43 / s44,
  H counts 1,000 rows, loss 6.55 = heavy CE 4.16 + H aux 2.40, 16 / 16 head tensors with gradient, strict export.
- 12-24 01:21 JST: queued in local_sched. None had started: the game (燕云十六声) held 6.4 GB of the card and 7 GB RAM.
  The GPU smoke has **not** run. Jobs start when the card is below 3000 MiB and free RAM is above 10-11 GB.
  `1224-012140-hreg-smoke` -> `1224-012141-hreg-front-s43` -> `1224-012141-hreg-c1-s43` ->
  `1224-012141-hreg-front-s44` -> `1224-012142-hreg-c1-s44` (each `--after` the one before).
- Card time, estimated (not measured): about 15 min smoke, 1.5 h per front, 1 h per C1, 5 h in all.
- Status / log: `D:/文档/molgap/.venv/Scripts/python.exe platforms/local/local_sched.py status` and `... log <id>`.
- A job stopped by a limit fails the jobs after it. Each stage resumes from its `last_checkpoint.pt`: submit the same
  command again (job record: `D:/molgap-artifacts/sched/jobs/<id>.json`, field `cmd`), then the later ones.
- The VRAM limit (5500 MiB growth x 1.25) stops a training job if another program takes a large share of the card.
- Score: `D:/文档/molgap/.venv/Scripts/python.exe experiments/pcqm_front_hreg_500k_20261224/score.py --step judge --runs
  D:/molgap-artifacts/front-hreg-500k-20261224/runs --out experiments/pcqm_front_hreg_500k_20261224/result.json`
  (run from this worktree; it has no `.venv` of its own). The command printed INCOMPLETE before any run.
- Deviation from the full-scale code: its trainer imports an IMS module whose own import is missing on this branch;
  `hreg_front.py` puts an empty stub in its place. The H store and objective used here do not touch it.
- 12-24: all five jobs DONE (rc 0, no preempts). Scored once: GO; see `decision.md`. No further step.
