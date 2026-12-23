# Decision (2026-12-23): INCONCLUSIVE, registered after the run

Full-scale (3,250,000 rows) two-stage run with a DeMol3D back end on the frozen full-scale M1 front, seed 42, IMS A100.
The run finished and was scored in December 2026 but was never closed; the branch commit called it unsubmitted prep code,
which was wrong. **No rule was frozen before the tail holdout was scored**, so there is no pass or fail verdict, and the
numbers below cannot be used to pick between models or to scale up.

Mechanical: stage 2 (50 passes, 6.546 h) and stage 3 (20 passes, 3.202 h) COMPLETE. Hours are sums of pass
times only. Science: INCONCLUSIVE.

## Tail holdout v1, scored once (128,606 rows, MAE in meV, final EMA)
| Readout | DeMol3D back (this run) |
|---|---|
| K=1 (expected distance) | 84.425 |
| K=8 | 83.013 |

Context only, not a comparison under a contract (from `pcqm_tgt_325m_s2s3_colab_20261207`): the GPT-T back with the same
sampled-distance finetune (M3) scored 84.934 / 83.052; the GPT-T back with the Expected-RBF finetune (C1) 81.356 / 81.249.
No full-scale DeMol3D back with the Expected-RBF finetune was found in the repository branches or artifacts.

## Deviations from the closure rules
- Registered after the run. `docs/operations/RESEARCH_PROTOCOL.md` asks for `retrospective_partial`, but
  `finalize` refuses it, so the record follows the GPT-T two-stage precedent (prospective mode, disclosed here).
- Scheduler job ids and queue/CPU hours were not retained. `stage2/selected_model.pt` and resume checkpoints are not held locally.

## Kept
`D:/molgap-artifacts/tgt-325m-demol3d-ims-20261207/` (stage 2 and 3 `final_ema.pt`, hashes verified 2026-12-23). The stage 2
weights are the only full-scale start point for a DeMol3D back with a different finetune; do not reclaim them.

## Reopen
A pre-registered 500K development comparison of the DeMol3D back with the Expected-RBF finetune against C1.
