# Local CutlassGT accuracy and throughput

2026-11-19 JST. Both serial RTX 5060 runs completed 60 passes, 46,860
updates and 5,998,080 train presentations each under the [protocol](protocol.md).
Both passed mechanical inspection. Selected predictions for the same 50,000
internal development rows have identical row IDs and targets.

| Model | Best EMA MAE (eV) | Best pass | Pass 60 MAE (eV) | Training and evaluation |
| --- | ---: | ---: | ---: | ---: |
| GPTrans-T BondLocal + PairUpdateNorm | 0.139748 | 47 | 0.140170 | 75.71 min |
| CutlassGT with prepared topology | 0.149477 | 29 | 0.154764 | 44.05 min |

CutlassGT cut time by 41.8% (1.72x throughput), including development
evaluation and checkpoints, excluding startup preflight. Its selected MAE
was 9.729 meV worse (paired 95% interval: +8.598 to +10.827 meV; 2,000 draws,
seed 42). It missed the -3 meV gate. Do not expand this recipe. The selected
point came 18 passes earlier, and continued training worsened development MAE
by 5.287 meV while online train error fell. This comparison tests the whole
architecture, not the CPU preparation alone. The preparation's equivalent
training-state check is recorded [separately](../cutlass_shuffle_5060/decision.md).

Run IDs: `local-pcqm-cutlass-100k-20261119-s42` and
`local-pcqm-gptrans-100k-20261119-s42`. Each retained native output is under
`D:/molgap-artifacts/runs/<run-id>/v1/output-native/`; it includes the
checkpoint, selected weights, trace, predictions, role record and SHA-256
manifest. The CutlassGT run's `v1/comparison.json` binds both sets of artifacts.
The first CutlassGT preflight lacked the local adapter in the source inventory
and made no optimizer updates. The corrected packages and receipts are
separate from that attempt. No remote launch or protected split access took
place. This is a local endpoint comparison, not a strict same-job replay
closure.
