# Full-capacity SSWL 100K decision

**POSITIVE_UNDER_CONTRACT for the second bond-local axis. STOP SSWL scale-up.**
At seed 42, the dual arm cleared the preregistered paired gate and retained
its advantage at equal walltime. Its pass-60 MAE missed the 140 meV target by
49.673 meV. The 50/50 blend with the aligned GPT-T reference increased error.

## Acceptance

Kaggle2 kernel `kaseichou/molgap-sswl-fullcap-100k-20261202-s42` version 1
completed on **one Tesla T4** (`NvidiaTeslaT4`). Its live source matched the
committed runner byte-for-byte. The 14 retained files matched their retrieval
hashes and the current Kaggle listing. The retained kernel log matched the
fresh Kaggle log byte-for-byte. Both arms completed all 60 passes, and the
artifact logs, summaries, and resume checkpoints agreed. Model construction
confirmed both parameter counts. Best and final EMA weights matched their
copies in the resume checkpoint.

The pinned development shard contains exactly 50,000 ordered source rows
500,000–549,999. The SHA-256 of its ordered little-endian float32 gap targets
is `5a8ef02a608f73dad257269d253d5c507b4e3aa480ce4c452b79e4384095b9a2`.
The runner writes predictions at `source_idx - 500000`. CPU recomputation
from the four saved arrays agreed with the logged MAEs within 0.0001 meV.
[Integrity and cohort](evidence/integrity.json)

## Paired development

| Arm | Trainable params | Mean s/pass | Total pass time (s) | Pass-60 MAE (meV) | Best MAE (meV, pass) |
|---|---:|---:|---:|---:|---:|
| Dual | 2,063,022 | 34.598120 | 2,075.887180 | 189.672916 | 189.606492 (56) |
| Single | 2,063,094 | 32.368415 | 1,942.104912 | 195.481442 | 194.649624 (45) |

| Endpoint | Dual − single (meV) | Paired 95% CI (meV) |
|---|---:|---:|
| Pass 60 | −5.808526 | [−6.969367, −4.647743] |
| Each arm's best | −5.043132 | [−6.118613, −3.935475] |
| Equal walltime, dual 56 vs single 60 | −5.874950 | [−7.002149, −4.717858] |

MAEs use float64 arithmetic on the stored predictions. Intervals use 2,000
paired row resamples with `default_rng(42)` and percentile bounds. At the
single arm's 1,942.104912 s cutoff, dual pass 56 had completed at
1,937.183788 s. Dual pass 57 completed at 1,971.779711 s. The latest
completed pass is also 56 using per-arm relative Kaggle log timestamps.
The retained dual best array provides the pass-56 predictions for the CI.

The two sequential arms total 4,017.992092 s of timed training plus
development passes. The final training summary was logged at 4,059.312367 s
and the last kernel log event at 4,066.612632 s (1 h 7 min 46.613 s).
Pass timers exclude setup and checkpoint writes. GPU billing and queue time
are unmeasured. [Paired endpoints](evidence/paired_development.json) ·
[Per-pass records](evidence/paired_pass_metrics.json)

## Cross-family residuals

The GPT-T probe provides two accepted 100K best-EMA checkpoints with exact
matching ordered row IDs and targets. The full-capacity PPGN matmul arm
provides pass-60 EMA predictions with the same pinned development manifest
and ordered row IDs. Its files match the PPGN acceptance receipt. Pearson
correlates signed prediction-minus-target residuals. Blends average
predictions with equal weights using the SSWL pass-60 EMA.

| 100K reference | Reference MAE (meV) | Dual r | Dual blend (meV) | Single r | Single blend (meV) |
|---|---:|---:|---:|---:|---:|
| GPT-T | 156.089581 | 0.705849 | 159.800954 | 0.662095 | 161.100683 |
| GPT-T pair_update_norm | 150.980936 | 0.720790 | 158.110786 | 0.679010 | 159.326164 |
| PPGN fullcap matmul | 182.597590 | 0.798803 | 173.865142 | 0.781589 | 175.710091 |

The dual–PPGN blend lowers PPGN MAE by 8.732448 meV and remains 17.775560 meV
above the primary GPT-T reference. The dual–GPT-T blend raises GPT-T MAE by
3.711373 meV. [Alignment and residual evidence](evidence/cross_family_residuals.json)

## Attribution

The dual advantage survives a 72-parameter difference in the single arm's
favor and a comparison at the same pass-time budget. This supports the
second-axis design over the parameter-matched wider pair FFN in this
protocol. Both arms had the same 60-pass exposure, six million training-row
presentations each. From pass 1 to 60, live training MAE fell in both arms.
Dual EMA development MAE improved through pass 56 and ended 0.066424 meV
above its best. The single arm's best came at pass 45 and its terminal MAE
was 0.831818 meV higher. The live-versus-EMA curves leave the cause of the
absolute performance gap underdetermined. The headroom to GPT-T and the
worse GPT-T blend support stopping the scale-up at this gate. Only the
declared training and development roles were consumed.
