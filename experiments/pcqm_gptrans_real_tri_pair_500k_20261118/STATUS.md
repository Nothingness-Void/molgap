# Status

Retrieved, mechanical closure pending. Run `pcqm-gptrans-real-tri-pair-500k-20261118-s42` (`nothingnessvoid/molgap-gptrans-real-tri-pair-500k-20261118-s42`, kernel id 145712047).
Updated 2026-11-20 JST.

- Segment 1 (`v1`, to pass 40): paused and retrieved. Same-pass EMA delta (`real_tri_pair - pair_update_norm`) -1.717 meV, which passed the -1.5 meV gate to launch `v2`.
- Segment 2 (`v2`, pass 40 to 60): submitted 2026-11-19 about 19:56 JST (receipt in `D:/molgap-artifacts/runs/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/operations_v2/`), finished, retrieved 2026-11-20 to `D:/molgap-artifacts/retrieved/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/version2`. Both arms reached 60/60 passes, 234,360 steps.
- Dev EMA 0.999 (read from the canonical traces, 50K internal development): pass 60 `pair_update_norm` 101.482, `real_tri_pair` 101.169 meV (-0.314 meV). Selected snapshot (lowest EMA dev): control pass 51 at 101.279, candidate pass 44 at 100.622 meV (-0.657 meV).
- Gate (`protocol.md`): `<= -3.0` meV and paired 2000-bootstrap 95% upper bound `< 0`. The point estimate misses the first test by more than 2 meV, so the candidate cannot pass.
- Not done: strict acceptance with diagnosis (bootstrap CI), role audit, closure, RML terminal record, archive, recovery. See [decision](decision.md). Tail holdout: not scored (needs the final selected checkpoints; one score per model).
