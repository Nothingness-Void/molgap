# DeMol-CIN RTX 5060 execution, round a2

2026-11-19. Exact-only tests on the `e7fd6d378` model, train rows only, FP32,
BS128, Torch 2.7.1. Artifacts: `D:/molgap-artifacts/demol-cin-execution-5060-20261119-a2`.
[run.py](run.py) holds every stage. No source under `src/` changed.

Keep: cached incidence counts (a1 candidate) plus one resident collation worker.
Drop: batch-level `other_src`/`other_dst`; two workers.

| Pair (A vs B) | Median gain | 95% CI | Verdict |
| --- | ---: | ---: | --- |
| original vs 1 worker | 9.4% (10.1 ms) | 8.9-10.4% | keep |
| original vs 2 workers | 9.3% | 8.7-9.9% | no better than 1 |
| original vs cached counts | 7.5% | 6.9-7.9% | keep |
| original vs counts + hoisted indices | 8.2% | 7.4-8.9% | see next row |
| counts vs counts + hoisted indices | 0.6% | -0.4-0.8% | no gain, drop |
| original vs counts + 1 worker | 17.3% (18.3 ms) | 16.1-17.6% | keep |

Six ABBA groups per pair, same process, 32 warm-up then 256 timed updates per
segment. Original ran 105-107 ms/update; counts + 1 worker 87.5 ms. GPU 43-45 C,
SM 2.78-2.84 GHz throughout.

Equivalence (every candidate, 32 updates vs the original): prediction bytes,
pre-clip gradients at every step, model, AdamW, both EMAs and scheduler are
bitwise equal. Worker batches match the in-process batches byte for byte on 160
steps (all fields), pinned. The kept pair was re-checked together.

Profile (16 steps, CUPTI 12.9 loaded by name because torch's 12.8 CUPTI fails
on this GPU): about 6,400 kernels per update, GPU busy about 30 ms, median
kernel 1.7 us. Sorts are 511 kernels (2.2 ms), indexing kernels 576 (3.0 ms).
The step is launch-bound, which is why the CPU-side changes pay.

Costs: Windows spawn cannot share the 6 GB cached cellular dataset (pickling it
raises MemoryError), so workers build each graph on demand from the memory-mapped
base (0.47 ms/graph, about 60 ms/batch, hidden behind the update). Worker start
is 21-23 s for one worker and 48 s for two. The main process builds the cache
once (about 49 s) only for the in-process path.
