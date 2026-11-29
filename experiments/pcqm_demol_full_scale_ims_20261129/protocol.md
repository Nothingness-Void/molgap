# Full-scale DeMol-CIN on IMS

Test whether replacing GPT-T seed 43 with a DeMol-CIN member improves the fixed two-member GPT-T ensemble on the PCQM4Mv2 Gap target.

## Frozen training

- Use S, the deterministic eager fast baseline from Item 1 (`b92073410`). Disabling determinism gave 1.13× speedup against a 1.5× gate. The deterministic CUDA Graph and combined paths gave 1.88× and 2.29× but shifted development MAE by −2.11 and +13.75 meV, respectively, outside the ±0.5 meV parity gate.
- Train one DeMol-CIN model with seed 42, FP32, TF32 disabled, physical batch 128 with drop-last, uniform DropPath 0.10, and capped rings. Use the frozen pass sampler, AdamW at 0.001 with weight decay 0.05 and clip 1.0, four warmup passes, and a 60-pass cosine schedule to 0.000001. Complete 1,523,400 updates across 60 passes. Keep primary EMA 0.999 and descriptive EMA 0.9999.
- Read only the fixed training interval [0, 3,250,000), topology shards 0000–0064. The recipe binds decoded training-label normalization (mean 5.69484785548952 eV, sample standard deviation 1.1609073178422544 eV), the source-index digest, and the manifest SHA256 `100716d0355e672d42fe50f693c096f5651b75c72fd5ab93667884434d570e5d`.
- IMS runs Torch 2.7.1. The standalone constructor initializes from seed 42. Its checked placeholder carries the serialized-state interface identity. The earlier 500K recipe's GPT-T state pin did not supply DeMol model tensors.
- Select the final pass-60 0.999 EMA. After retrieving and verifying the completed run, score it once offline on `tail_holdout_v1`. Official validation and both test roles are unauthorized. Reuse saved GPT-T predictions. Development is disabled and no intermediate model is scored.

## Fusion decision

Compare equal-weight DeMol s42 + GPT-T full s42 against equal-weight GPT-T full s42 + s43, whose recorded MAE is 85.349 meV. Align predictions, targets and row identities before differencing absolute errors on each row. Define Δ as candidate minus reference MAE in meV. Use 2,000 paired row bootstrap draws with NumPy `default_rng(42)` and the 97.5th percentile as the upper bound. **KEEP** requires Δ ≤ −1.0 meV and a 95% interval upper bound < 0. Otherwise the result is **NULL**. An incomplete run, invalid weights or identity mismatch is inconclusive.

## Segments and cost

- Use one serial-chain item with one A100, 16 CPU cores, and at most 24 hours per segment under the V4 adapter. The launcher reserves 120 seconds and the driver leaves another 1,800 seconds for shutdown/checkpointing. Checkpoint every 128 steps and resume only the same bound run after the scheduler releases the paused predecessor.
- Provisional JST start slots are Dec 2, 3 and 4 at 09:00 for segments 1–3, then Dec 7 at 09:00 for the next segment. A delayed segment can use a later pre-maintenance slot only if its full walltime ends by Dec 6 at 09:00 JST. The queue-start check pauses a late start before training. Defer remaining work to Dec 7 at or after 09:00 JST. The scheduler and its maintenance notice govern actual starts. [RCCS queue and walltime rules](https://ccportal.center.ims.ac.jp/en/manual/queues)
- Four segments provide up to 96 allocated hours. The older A100 rate projects about 88 device-hours including overhead, or 6,688 points at 76 per allocated hour if the wall time is 88 hours. Record measured A100-hours, queue time, wall time, CPU use, points, build time, RSS and completed steps by job ID. Reassess the allocation if four segments do not finish. Partial learning curves do not drive stops.
- Place the manifest in the IMS fixed-root subset directory and sync the installed V4 registry before staging. The family worker links topology files from the fixed store into its run mount. Keep the cell cache and scratch under the run output. Build cells in one process with zero training loader workers. The pre-training guard exits 3 if process peak RSS after the cell build exceeds 85% of the 30 GB allocation from 16 cores (25.5 GB).
