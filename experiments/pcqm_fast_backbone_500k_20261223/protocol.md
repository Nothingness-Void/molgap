# Compiled FP16 fast backbone: T4 step time and C1 accuracy parity (frozen 2026-12-23, before any run)

Not a new research route: the accepted 500K recipe, run with a faster forward. Scripts carry their usage in `--help`.

- Speed (`pair.json`, `timing.py`): ms per optimizer step for M1, M2, C1 at batch 256 on one T4 each, second pass of a
  cell; old FP32, fast eager, compiled FP32, compiled FP16. No accuracy claim.
- Accuracy (`pair_acc.json`, `score_c1.py`): C1 heavy front, 20 passes, seed 42, two arms: compiled FP32 and compiled
  FP16, each against the stored FP32 seed-42 run of `pcqm_c1_passes40_500k_20261216` (stage B): same M1/M2 weights,
  data, source and config, checked by the scorer. Dev rows >= 501,000, K=1, final EMA. Each mode is adopted for C1 only
  if it is at most +0.5 meV worse; a pass is one seed and needs a second one before full-scale use.
- Amended 2026-12-23 before any accuracy run, after the T4 timing: compiled FP32 gives most of the speedup (C1 1.47x of
  1.58x), so it takes one card instead of FP16 seed 43.
- FP16 applies wherever gradients are enabled. That includes the frozen M1 sample in C1; dev metrics stay FP32.
- Changed before the accuracy run (`fp16_check.py`): the scaler starts at 2^10, not 65536, which skipped steps
  1 to 3 times in the first 45.
- Limits: one seed per mode; compiled dropout draws differ from eager; the stored runs used torch 2.11 (the scorer does not
  check the image). Tail, official valid and test are not read.
