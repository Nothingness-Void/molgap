# Progress

- 12-16 23:06 JST: pushed pair_s42 (kaggle2) and pair_s43 (kaggle3) into the second GPU slot of each account. Est. 8.4 h,
  cap 10.25 h. Isolated start-up check passed for both fronts before the push.
- Retrieve with `pair.py retrieve`; apply protocol.md; then close. If a lane paused: add `"kernel"` to `resume` in both
  arm.json, commit, `push --execute --min-quota-hours 1`.
- Quota note: these share kaggle2/kaggle3 with the polar-H replicate pairs; those resumes need about 1 h each and also
  `--min-quota-hours`.
