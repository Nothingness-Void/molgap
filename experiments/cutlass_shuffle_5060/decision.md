# CutlassGT shuffled FP32 execution on RTX 5060

Keep CPU preparation of the original damped Laplacian inverse diagonal for
shuffled execution. The preparation uses the real batch's padded shape and
sends only its inverse diagonal. The GPU retains the original FP32 random-walk
recurrence. It skips the dense round trip, the inverse wait and graph-count
scalar reads in the normal prepared forward.

| Serial session | Milliseconds per update | Molecules per second |
| --- | ---: | ---: |
| Original CutlassGT, warm-input reverse pair | 38.092 | 3360 |
| Prepared CutlassGT, warm-input reverse pair | 37.009 | 3459 |
| Prepared CutlassGT, first serial comparison | 38.255 | 3346 |
| K1 single-forward AdamW, first serial comparison | 53.683 | 2384 |
| K1 single-forward Muon, first serial comparison | 101.381 | 1263 |

The warm-input paired result reduces end-to-end update time by 2.84%.
Within the first serial comparison, prepared CutlassGT processed 1.40 times
as many molecules per second as single-forward K1 AdamW and 2.65 times as
many as K1 Muon. These are different model/optimizer stacks, with the same
hardware, train view, shuffled row order, FP32 and batch size. Timings include
loading batches, CPU preparation, transfer, forward, backward, optimization,
EMA and atomic checkpoints. The warm-input pair excludes the common initial
fill of PyG's graph cache. Each trial used 1,562 updates and 199,936
presentations over two passes. No development evaluation was part of this
diagnostic.

Across 24 batches from the two shuffle orders, topology, predictions and
all parameter gradients were bitwise equal, including direct topology without
preparation. In the warm reverse pair, model, last gradient, AdamW, EMA,
scheduler, RNG and per-pass metrics matched exactly after 1,562 updates per
path. The first run's training tensors, scheduler and metrics also matched.
Its RNG hash differed because only the prepared arm was reseeded after the
parity probe. Reseeding both arms made the reverse comparison fully exact.
That fix was confined to the benchmark.

Source is src/molgap/cutlass_gt.py in this checkout. The exact loaded source
and benchmark hashes are pinned in warm_reverse_comparison.json. The original
source was read from 5a22dc684e49b05bb21043e2683b9254e471cc69. Checkpoints and
final EMA files are retained under D:/molgap-artifacts/cutlass-shuffle-5060-20261119-a1
and D:/molgap-artifacts/cutlass-shuffle-5060-20261119-a2.

The material gain here is throughput versus K1. The isolated operator effect
is small because the remaining blocks and training update dominate wall time.
The next discriminator is development MAE versus the frozen GPTrans-T control.
This execution diagnostic leaves model selection and existing remote releases
under their existing contracts.
