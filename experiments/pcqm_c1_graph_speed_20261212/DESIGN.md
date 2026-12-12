# C1 graph speed: design

## Goal

Same result, less wall time per C1 chain. No lever may change what C1 learns beyond the gates below.

## Levers, ranked

| # | Lever | Saving | Risk | Status |
|---|---|---|---|---|
| 1 | Dev eval every 3 passes, last pass always | -13.7 s per skipped pass, about 6.7% of a 40-pass C1 | Weights bitwise equal (deterministic). Dev curve keeps 14 points. | MEASURED on the 25,600-row window |
| 2 | Static per-batch cache (shortest paths, pair lists, bins) | C1 train step -4 to -6% | Bitwise equal (deterministic) | MEASURED |
| 3 | Whole-step CUDA graph on padded static shapes | -20 to -25% of the C1 train step | Not bitwise vs unpadded: padding changes the sum order | ASSUMED |
| 4 | No host sync (pair lists from ptr on the CPU, counts precomputed, no bincount) | About 0 alone | `eager_nosync` is bitwise equal on CPU | Needed for lever 3 |
| 5 | Front graph, "approximately equal" | Attribution, not a fix | See below | Toy test MEASURED |
| 6 | Eval-path caching, larger eval batch | About 2 min per chain after lever 1 | Low | Do last |

Out of scope: TF32 and bf16. They change results by +0.12 to +1.0 meV.

**Lever 1.** Apply it through a launcher in this directory. Never edit the shared `run_cf.sh`. The real chain needs a user OK.

**Lever 2.** Full 250K residency, computed on the CPU (`cache_budget.py`): 2.41 GB with orig plus cache, 1.61 GB with the padded pack. It fits. Still check the `FASTCACHE` line in the first real run.

**Lever 3.** The step is launch-bound: enqueue time over synced time is 0.93 to 0.98. The ceiling is pure GPU time, which nobody has measured yet. Rough estimate: M3 forward and backward about 72 ms, M1 forward about 24 ms, against 122 to 125 ms now. The graph covers 12 keys (B=256, L=7 to 18). 6 batches per pass stay eager: the partial last batch and L=4, 5, 6. CPU check of the padded step: fp32 gradient diff at most 2.7e-7 relative, fp64 2.2e-15.

**Lever 5.** A toy GPU test showed that capture plus capturable fused AdamW plus tensor lr plus dropout is bitwise equal to eager. The eager front steps follow from the code: `MIN_BATCHES_PER_KEY = 4` and full batches only (`padded.py:127`, `padded.py:141`). The one remaining cause is padding (CPU: 2 of 325 gradients differ by about 1e-7). The R1 front 3-arm run decides it. If graph-padded equals eager-padded bitwise, capture is exact and padding is the only source. We then accept it only through the tolerance gates.

## Expected result

If levers 1 to 3 all pass, one C1 pass drops from 133 s to about 95 s (about -29%). ASSUMED until R0 runs.

## Gates (written before any run)

Dev cohort only. Never the tail. The official valid set is report-only.

- **G0, CPU. DONE, PASS.** Real batches, including the largest L, the partial batch and the no-DFT molecule. fp64 loss and gradient rel diff at most 1e-10. fp32 per-tensor max |dg| at most 1e-6 times max |g|. Dropout on with the same seed passes the same tolerance. `eager_nosync` is bitwise equal. 3 optimizer steps in fp64 stay within 1e-10. Graph mode on CPU raises.
- **G1, GPU, short.** 25,600 rows, 4 passes, deterministic.
  - Precondition: `Cd_orig` equals `Cd_orig_2` bitwise (R1 runs both). Front repeat too.
  - graph equals padded_eager bitwise. If not, it is a capture bug: stop.
  - padded vs orig: max weight diff at most the non-deterministic orig-vs-orig floor of the same window, and |dev delta| at most 0.05 meV every pass. TF32's 0.12 meV must fail.
  - Speed: graph train step at least 1.15x orig (non-deterministic, R2). Otherwise stop the graph line.
  - R0: if GPU kernel time is above 0.87 of the step wall time, stop the graph line.
- **G2, full length. Later request, only if G1 passes.** 2 seeds, 250K rows, 40 passes. Graph vs eager at the same seed and rows (reuse existing eager runs if code path, rows and seed match). Pass: each seed |dev delta| at most 0.5 meV (repo convention) and mean delta at most +0.5 meV. Floor: any seed with |delta| above 1.33 meV (GPT-T 500K seed range) fails, whatever the speed. 1.63 meV (100K init spread) is context only.

`gpu_request.py` computes the G1 and R0 verdicts and writes them to `results.json` under `gates`.
