# Decision

The IMS serial chain is closed. The GPTrans-T baseline is the reference, and all three candidates are negative under this single-seed 100K screen. All arms completed 46,860 updates and 5,998,080 sample presentations. Development EMA Gap MAE selected the checkpoints. The 128,606-row tail scores report generalization after selection.

| Arm | Passes | IMS arm wall (s) | Best pass | Best dev EMA (meV) | Pass-60 dev EMA (meV) | Tail MAE (meV) | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base-100k-s43` | 60/60 | 7167.3 | 51 | 139.185056 | 139.379963 | 153.705731 | `CLOSED` |
| `clg-self-100k-s43` | 60/60 | 7374.5 | 47 | 137.411803 | 138.178259 | 154.013291 | `NEGATIVE_UNDER_CONTRACT` |
| `clg-shallow-100k-s43` | 60/60 | 7322.1 | 45 | 139.634117 | 139.746979 | 157.004431 | `NEGATIVE_UNDER_CONTRACT` |
| `motif-site-100k-s43` | 60/60 | 2588.3 | 42 | 165.335923 | 168.245658 | 183.547795 | `NEGATIVE_UNDER_CONTRACT` |

## Failure-mode attribution

- **Self gate.** Development MAE improved by 1.773 meV, but tail MAE regressed by 0.308 meV against the baseline. The reversal is consistent with dev-set overfit and shows that the development gain did not generalize to the tail in this seed.
- **Shallow gate.** Development MAE worsened by 0.449 meV against the baseline and by 2.222 meV against the matched self gate. Tail MAE worsened by 3.299 meV against the baseline. The matched gate comparison implicates the block-3 read. Degraded block-9 feature quality is the proposed mechanism.
- **MotifSiteGNN.** Development and tail MAE worsened by 26.151 and 29.842 meV against the baseline. The large deficit is consistent with underfitting on PCQM 100K from coarse functional-group motif pooling and three local GINE layers. This comparison changes both factors together.

## Evidence and scope

The [serial summary](evidence/serial_summary.json) and [retrieval receipt](evidence/retrieval.json) bind the two IMS job IDs, source, and retained output digests. Each arm's closure evidence retains the training log and offline evaluation report. IMS arm wall time also measures elapsed time on one allocated A100. Queue and CPU hours are unavailable. The configured 5,400-second arm budget was a start allowance. The first three arms exceeded that duration and the fourth completed in the resumed serial job.

The RML records are retrospective and context-only. The observed deltas are single-seed point estimates. The motif replay reproduced development MAE within 0.000030 meV, and its table entry uses the IMS training log.
