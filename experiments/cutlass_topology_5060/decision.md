# CutlassGT FP32 operator diagnostic

Retain the topology patch for repeated fixed-layout batches. The patch uses
the original topology operator once per device-resident batch and removes
one redundant graph-count synchronization from the forward. All 12 batches
matched predictions, normalized loss and every parameter gradient bitwise
with deterministic CUDA. Native CUDA repeated reference runs diverged by
similar small amounts as the cached run.

| Variant | Deterministic ms/batch | Native ms/batch |
| --- | ---: | ---: |
| Reference | 39.96 | 34.60 |
| Reuse edge indices and node masks across layers | 40.17 | 34.20 |
| Cache topology | 37.29 | 32.31 |
| Both | 37.07 | 32.15 |

The measured work is a forward/backward on GPU-resident 128-molecule batches.
It excludes collation, optimizer, loading, validation and checkpointing. Cache
preparation took 28.27 ms for the 12 batches in the deterministic run and used
989,696 bytes. The two final profile attempts took 27.32 seconds of measured
process work after Python imports. GPU and CPU device time were not recorded.

The standalone index patch had an inconsistent timing effect. Keep it as
diagnostic evidence. Graph-wise reuse after shuffling changed the original
topology by up to 1.91e-6. Use the fixed-layout patch only with the same
batch layout, device, and FP32 context. Keep the training and model ranking
recommendations unchanged.

[Deterministic measurement](measurement.json)
[Native measurement](measurement_native.json)
[Operator patch](operator.patch)
