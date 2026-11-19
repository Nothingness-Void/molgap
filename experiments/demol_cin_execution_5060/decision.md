# DeMol-CIN RTX 5060 execution result

2026-11-19 JST. Retain **incidence count reuse** as a local execution
candidate. Do not move the ring projections or change the Kaggle
continuation. The [diagnostic](protocol.md) used the `e7fd6d378` model,
Torch 2.7.1+cu128, deterministic FP32 without TF32, BS128, and train only.

| Serial order | Original warm ms/update | Cached counts warm ms/update | Time reduction |
| --- | ---: | ---: | ---: |
| Original then cache | 91.55 | 84.65 | 7.5% |
| Cache then original | 91.04 | 89.31 | 1.9% |
| Mean | 91.30 | 86.98 | 4.7% |

Each warm window covered 128 updates including collation, preparation,
transfer, forward, backward, clipping, AdamW and EMA. First 16 updates after
recreating model and loader averaged 99.42 vs 91.08 ms/update, with the
cellular dataset already cached. Opening and verifying the train-only view
took 0.28 s and building its cellular cache took 38.10 s once.

Baseline profiling averaged 99.82 ms/update with instrumentation: forward
43.59 ms, backward 34.81 ms, collation 12.78 ms host wall, and combined batch
preparation and transfer 0.71 ms. Within forward, scatter means took
16.97 ms inclusive, linear projections 13.00 ms, and ring projections 1.02 ms
within that linear total. These windows are nested and not additive. Stream
timings include launch gaps, not just GPU kernel busy time.

- Cached denominators: identical prediction bytes on 32 updates, identical
  pre-clip gradients at steps 1, 2 and 32, and identical final model, AdamW,
  primary and auxiliary EMA and scheduler. Aggregation order and FP32
  division stayed unchanged.
- Projection before membership gather: prediction max difference
  `1.549721e-6` in normalized model units over 32 updates; pre-clip gradients,
  model, AdamW and both EMAs differed. This changes the shape of the GEMM
  and where repeated gradient contributions are summed. It failed the exact
  execution gate and was not timed.

[Measurement](measurement.json) and [diagnostic recipe](diagnostic_recipe.json)
identify the tested inputs. [Benchmark](benchmark.py) regenerates the two
source overlays from the frozen model. Generated overlays and raw log are
retained under `D:/molgap-artifacts/demol-cin-execution-5060-20261119-a1`
and its sibling `.log`. No development labels, official valid, test or
tail rows were read. No precision training, remote work or adoption.
