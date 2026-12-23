# Decision: whole-step CUDA graph for M2, C1 and the half front (infrastructure speed measurement, 2026-12-23)

Verdict under `protocol.md`: **KEEP `graph`, `compile` and `graph_compile` for all three stages**: each is faster than
`old` net of its one-time cost, and its dropout-off differences are of the same order as repeated `old` runs and below a
1e-7 weight perturbation. **No default training path is changed**; using it means attaching `static_step.StaticStep` to
the owner's runner. No full training was run, so no accuracy claim.

**What recording adds.** Alone it gives 1.17-1.21x per step over `old`; with the GPU busy 0.80-0.83 of the `old` step,
removing all host idle time would give about 1.21-1.25x. On top of `compile` the gain repeated only for the half front
(1.14x and 1.07x in the two kernels). For M2 (1.02x) and C1 (1.06x) it is inside the spread of repeated `old` timings
(5-7%), and net of one-time cost it is about 1.01x and 1.04x. It also reserves 1.2-1.9 GB more VRAM.

## Measured on Tesla T4 (torch 2.11, batch 256, 300 batches spread over a pass, second sweep)

Sources: kernel `nvoid912/molgap-step-graph-timing-500k` v1 (commit `04169f14`; M2, C1) and
`nvoid912/molgap-step-graph-parity-500k` v1 (commit `aebbbf89`; half front, plus C1/half parity). Outputs in
`D:/molgap-artifacts/step-graph-20261223/`; `result.json`, `result_parity.json`.

| ms/step (speed-up) | old | graph | compile | graph_compile |
|---|---:|---:|---:|---:|
| M2 pretraining | 167.3 | 138.8 (1.21) | 119.9 (1.40) | 117.1 (1.43) |
| C1 finetune | 229.0 | 195.8 (1.17) | 164.0 (1.40) | 154.6 (1.48) |
| half front | 101.2 | 84.3 (1.20) | 77.7 (1.30) | 72.8 (1.39) |

Over the whole schedule, hours, one-time cost and per-pass evaluation included (**estimated** from the steps above,
1954 steps per pass):

| net hours (speed-up) | old | graph | compile | graph_compile |
|---|---:|---:|---:|---:|
| M2, 50 passes | 4.71 | 3.95 (1.19) | 3.46 (1.36) | 3.44 (1.37) |
| C1, 20 passes | 2.63 | 2.27 (1.16) | 2.02 (1.30) | 1.95 (1.35) |
| half front, 60 passes | 3.44 | 2.89 (1.19) | 2.68 (1.28) | 2.56 (1.34) |

One-time cost (s), M2 / C1 / half: graph 19 / 24 / 14 (packs and capture of 14 buckets); compile 344 / 529 / 227;
graph_compile 537 / 629 / 367 (its first sweep compiles beyond the captured buckets, most likely the graph for the
owner-step tail batch). Evaluation per pass (s): 12.6 / 25.2 / 8.5 eager, 8.3 / 17.3 / 5.4 compiled.
Reserved VRAM: old and compile 2.3-3.5 GB, graph and graph_compile 3.4-5.1 GB. Resident packs 0.79 GB.

One full M2 `old` pass through `Engine.run`: 361 s training + 12.6 s evaluation (the extrapolation above gives 327 s,
10% less). The `graph_compile` full pass was skipped on the time budget.

Upper bound, information only: GPU busy / wall of the `old` step was 0.83 (M2), 0.80 (C1), 0.80 (half), from 8
profiled batches.

## Consistency

- CPU float64, dropout off, real batches (mixed sizes, tail-sized, a molecule without DFT): padded step vs the owners'
  code, loss relative difference <= 2e-16, gradient <= 9e-15, same parameters without gradient (`verify_cpu.json`).
- T4, dropout off, `Engine.run` over 12 batches x 4 passes with LR changes, evaluations and a resume into a new engine
  (graphs re-captured). Relative RMS difference of the final weights from the first `old` run:

| | old repeats | old, weights x(1+1e-7) | graph | compile | graph_compile |
|---|---:|---:|---:|---:|---:|
| M2 | 6.7e-8 to 6.9e-8 | 4.4e-7 | 6.6e-8 | 1.9e-7 | 2.0e-7 |
| C1 | 2.3e-8 | 1.9e-7 | 2.2e-8 | 6.2e-8 | 6.0e-8 |
| half | 5.3e-8 to 7.0e-8 | 4.4e-7 | 5.8e-8 | 1.0e-7 | 9.8e-8 |

  Compiled code is above the pure repeat noise and below the 1e-7 perturbation. EMA behaves the same; dev metrics differ
  by under 0.001 meV (M2, C1).
- T4, dropout on: two replays of one batch give different losses (fresh masks). After reseeding, the loss of the
  replayed graph (also compiled) equals the owner's eager step to the printed digits in all three stages. This needs
  Inductor `fallback_random=True` in `graph_compile`; the plain `compile` mode keeps its own dropout draws.

## Limits

- One run per mode. The `old` step is host-bound and sensitive to the other lane: a second `old` timing differed by
  +5% (M2), +7% (C1) and +23% (half front, while the other lane was compiling). In the first kernel the half front's
  first `old` read 129 ms under that contention; it is not used (its second `old` there was 110 ms: graph 1.29x,
  compile 1.34x, graph_compile 1.54x).
- Compile times were measured with two lanes sharing the kernel's CPUs.
- Pass and schedule times are extrapolated; `graph_compile` was never run for a full pass or a full schedule.
- Not supported: the unfrozen C1 arm (KL anchor), recycling or value-head front arms, FP16, batch sizes or bucket
  shapes not seen at setup (those batches take the owner's step; here 2 of 1954).
- Padding changes summation order, and compiled code changes rounding; neither is bitwise equal to `old`.
- Outputs do not say whether a full training run ends at the same dev error.

No tail, official valid or test row was read.

RML record (`trajectory.json`, `retrospective_partial`) was written after the runs; `protocol.md` was fixed before them.
