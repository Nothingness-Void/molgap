# Progress

- 12-16 22:20 to 22:34 JST: pushed four pairs (seed 43 kaggle2, 44 kaggle3, 45 and 46 kaggle1). Two earlier seed-43
  versions failed at start (torch_geometric not installed; molgap.pcqm_wedge not embedded); no training was lost.
- 12-16 22:42: all 8 chains log training passes (stage A). M2 pass time about 320 to 365 s.
- Next: wait for the kernels (cap ends about 10:00 JST 12-17). `pair.py retrieve` every pair first. The polar lanes
  will probably pause in stage C: resume = add `"kernel": "<owner>/<slug>"` to `resume` in BOTH arm.json of that pair,
  commit, `push --execute --min-quota-hours 3`. Do not edit polar_chain.py or any trainer before the resumes.
- Then score sel locally (queue or CPU), apply the rule in protocol.md (with both addenda), write decision.md, close.
