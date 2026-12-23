# DeMol / DeMol3D training-step speed (infrastructure measurement, 2026-12-23)

New code only; the reference experiment and `src/molgap/` are unchanged. `python <script> --help` owns the flags.

- `fastdemol.py`: GPU-resident store, padded static-shape collation, whole-step CUDA graph per bucket.
- `fastengine.py`: `engine.Engine` with the step replaced; schedule, EMA, evaluation and checkpoints unchanged.
- `verify.py`: CPU float64 check that padded and reference batches give the same losses and gradients.
- `bench.py`: ms/step per variant; `--parity` compares trained weights against reference-vs-reference.
- `profile_step.py`: GPU time of each prefix of the step.
- `m1fp16_check.py`: how much fp16 in the frozen M1 changes the sampled distances and the dev score.
- `t4.py`, `pair.json`: the Kaggle T4 run (timing, one Stage 3 pass for dev comparison).
- `pass_local.py`: the same Stage 3 pass and dev score on the local card.

FP32 variants keep the reference arithmetic. `+fp16` and `+m1fp16` change numerics and are timing-only:
they are not qualified for adoption.

`results_t4_v1_*.jsonl` are from kernel `kaseichou/molgap-demol-speed-t4-500k` v1 (source `d8bf3b4a4`). That version
had the default compile limit and no reset between modes, so its `m1compile` timings and the pure-DeMol
`graph+compile` full pass partly ran uncompiled (upper bounds). Its pure `graph+compile+fp16` full pass ran
uncompiled and is not an fp16 result.

`results_stage3_passes_local.jsonl` (RTX 5060): `eval2_seconds` and `dev_k1_mae_meV_again` are a second evaluation
of the raw (not EMA) weights; only its time is meaningful next to the first one.
