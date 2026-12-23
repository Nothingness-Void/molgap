# Whole-step CUDA graph for M2 pretraining, the C1 finetune and the half front: rule fixed before the T4 run

Infrastructure speed measurement (no accuracy conclusion, no full training). No production default changes. Dev rows
only; no tail, official valid or test row is read.

## Groups (same card, same batches, per stage)

`old` unchanged code; `graph` padded static step replayed as a CUDA graph (fast forward rewrite, not compiled);
`compile` the existing `fast_backbone` compiled forward; `graph_compile` both.

## Adoption rule (set by the user)

A group is kept when

1. it is faster than `old` net of its one-time cost (pack building, warm-up, capture, compile) over the stage's real
   schedule (M2 50 passes, C1 20, half front 60), by any margin; there is no minimum speed-up; and
2. its results are not worse: with dropout off, its weight, EMA and dev differences from `old` are of the order of the
   differences between repeated `old` runs (and an `old` run with weights perturbed by 1e-7). Bitwise equality is not
   required.

Small gains count and may be stacked. The GPU-busy share of the `old` step is reported for information only; it does
not stop any measurement.
