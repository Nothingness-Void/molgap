# Independent SSWL 100K decision

**POSITIVE_UNDER_CONTRACT** for the dual axis. At width 16 and seed 42, adding
the second bond-local axis lowered pass-60 EMA development MAE by 11.959122
meV. The paired 95% interval was entirely below zero, satisfying the
[preregistered gate](protocol.md). The single arm is the completed control.

## Acceptance

Kaggle kernel `kaseichou/molgap-sswl-100k-20261201-s42` version 1 completed.
All 14 output files and the kernel log were retrieved under
`D:/molgap-artifacts/retrieved/pcqm-sswl-100k-20261201-s42/` and verified by
SHA-256 against the retrieval receipt. Both arms completed passes 1–60.
Their downloadable logs match Kaggle stdout and the resume checkpoints.
The four saved prediction arrays each contain 50,000 finite values in
source order 500,000–549,999, established by the pinned development shard
and the runner's indexed writes. Both pass-60 MAEs and dual best MAE
reproduce bit-for-bit with batched FP32 reduction on CPU. The single best
replay is one FP32 ULP above the log on CPU and two ULPs above it on local
CUDA. The largest discrepancy is 0.0000000298023224 eV.
[Integrity record](evidence/integrity.json)

## Paired development results

MAEs below are the logged EMA values. Deltas use the saved predictions and
FP64 row arithmetic. Intervals use 2,000 paired row resamples with
`default_rng(42)` and the 2.5th and 97.5th percentiles.

| Endpoint | Dual MAE (eV) | Single MAE (eV) | Dual − single (meV) | 95% CI (meV) |
|---|---:|---:|---:|---:|
| Pass 60 | 0.198438763618 | 0.210397943854 | −11.959122 | [−13.214410, −10.631811] |
| Each arm's best (59 / 57) | 0.198425546288 | 0.210355818272 | −11.930341 | [−13.190295, −10.609328] |
| Latest completed evaluation at equal time (52 / 60) | 0.198601052165 | 0.210397943854 | −11.796892 (logged) | Unavailable |

The dual arm used 21,198 parameters and 1100.956993979 s. The single arm
used 19,662 parameters and 960.683116112 s. Wall time sums the logged
training and evaluation durations, excluding setup and checkpoint writes.
At the 960.683116112 s cutoff, dual pass 52 had completed at 954.251992218 s.
Dual pass 53 finished at 972.650253139 s. The retained dual checkpoints and
prediction arrays cover passes 59 and 60, so an evaluation at the exact
cutoff and a row-bootstrap interval for the pass-52 comparison are unavailable.
[Paired analysis](evidence/paired_development.json)

## Cross-family residuals

Pearson correlations and 50:50 blend deltas are unavailable for both GPT-T
and DeMol on this split. The retrieved 100K references cover rows
100,000–149,999. The GPTrans-T files found on rows 500,000–549,999 used
500K training rows. [Reference search](evidence/cross_family_residuals.json)

The second-axis signal survives the observed time comparison at this width
and seed. The dual adds 1,536 parameters and takes 14.60% longer over 60
passes, so the current ablation leaves a capacity explanation open. Keep
the dual axis for a separately authorized wider, parameter-matched,
multi-seed comparison. Save per-pass predictions for equal-time inference.
Generalization across seeds and model sizes remains unmeasured. Only the
declared training and development data were used.
