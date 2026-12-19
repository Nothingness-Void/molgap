# Progress
- protocol.md committed first (ae14c8c2d), before any group was computed.
- canon.py: canonical keys for rows [0,550000) (71 s, 10 unparsable). analyze.py: groups, floor, C1 comparison, verdict, selection bias,
  post-hoc sibling split. swap.py: DFT geometry difference between group members.
- Frozen verdict: INSUFFICIENT_N (band >=8 has 5 dev molecules); 3-4 and 5-7 bands ratio 0.61-0.62.
- Files: result.json (all numbers), evidence/canon.npz, evidence/gid_*.npy, evidence/swap.json.
- No RML registration, no push, no GPU, tail and official valid/test not read.
- evidence/canon.npz and gid_*.npy are regenerable (canon.py, analyze.py) and not committed.
- RML registered 2026-12-19 after the run (INCONCLUSIVE, T-pcqm-duplicate-graph-floor-20261219): plan.json, closure_in/, rml/, rml_closure/, evidence_tracked/result_snapshot.json, policy under research_memory/policies.
