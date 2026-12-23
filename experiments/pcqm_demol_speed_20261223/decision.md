# Decision: DeMol training-step speed (infrastructure measurement, 2026-12-23)

**Written after the fact** (2026-12-23, after the runs). No protocol or prospective record was frozen before them; the
acceptance line used overnight was "same-seed dev difference at most 0.5 meV". `README.md` owns the code and file list.

Verdict: `INFRASTRUCTURE_ONLY`. The fast FP32 path for the DeMol3D Stage 3 finetune is faster on a T4; it is **not**
adopted in any production or full-scale code. No tail, official valid or test row was read.

## Measured: one full Stage 3 pass on a Tesla T4 (500K, batch 256, 1954 steps, from the Stage 2 weights)

Kernel `kaseichou/molgap-demol-speed-t4-500k` v1, source `d8bf3b4a4`; `results_t4_v1_stage3.jsonl`.

| Run | training | first evaluation | dev K=1 MAE |
|---|---:|---:|---:|
| reference | 483.1 s | 23.8 s | 98.539 |
| reference, other RNG stream | 475.3 s | 23.8 s | 98.248 |
| fast (whole-step CUDA graph + compile, FP32) | 296.0 s | 45.9 s | 98.153 |

Dev scores here are over **all of rows [500000,550000)** (50,000 molecules), not the [501000,550000) rows used in the
500K accuracy closures, and follow a single Stage 3 pass: do not compare these absolute MAEs with those.

- Training of the pass: 475-483 s to 296 s (1.61x-1.63x). With the evaluation as timed here: 1.46x-1.48x.
- Fast minus reference, same seed: -0.39 meV. Reference against itself with another RNG stream: 0.29 meV.
  **One seed, one pass**; this is not an endpoint comparison of a finished schedule.
- One-time setup of the fast run: 161.9 s (the reference: under 0.1 s), not in the pass times.

## Timing only (no accuracy check, not qualified)

Mean ms per step over 200 timed steps, same kernel, Stage 3: reference 263.4, graph 187.7, graph+compile 154.5,
graph+fp16-M1 173.9, graph+compile+compiled M1+fp16-M1 134.9, the same plus fp16 backbone 89.0. Stage 2: reference 194.6,
graph 128.3, graph+compile 96.6. Single DeMol-CIN steps are in `results_t4_v1_pure.jsonl`.

- **Some of these timings did not actually compile.** v1 ran with the default limit of 8 specialisations per code object
  and no reset between modes: the `m1compile` timings and the pure-DeMol `graph+compile` full pass partly ran uncompiled
  (upper bounds); the pure-DeMol `fp16` full pass ran uncompiled and is not an fp16 result. Fixed in `53a498df0`; no T4
  re-timing is in this experiment's files.
- **FP16 changes numerics and has not passed an accuracy check.** A local scoring check of fp16 in the frozen M1 alone
  moved the dev score of one state by -0.008 meV (`results_m1fp16_local.jsonl`); that does not test training.
- Local RTX 5060 Stage 3 passes of the compiled variants are in `results_stage3_passes_local.jsonl` (no reference pass in
  that file, so no local ratio is claimed).

## Cost

Kaggle T4x2, one kernel: 2578 s wall (`status.json`), both lanes. Local RTX 5060 time was not recorded (`costs/`).

## Not established

An endpoint accuracy check over a full schedule, a second seed, a T4 measurement of the compiled-M1 and fp16 variants as
full passes, and any full-scale use.
