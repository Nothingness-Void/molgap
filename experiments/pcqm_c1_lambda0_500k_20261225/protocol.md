# C1 denoising weight 0 against 0.1 on the polar-H chain (500K; frozen 2026-12-25, before any result)

**Question.** Lowering the C1 distance-denoise weight 0.5 -> 0.1 gave -0.48 meV [-0.69, -0.27] over four seeds
(`pcqm_c1_polar_lambda_500k_20261223`). Is the remaining 0.1 still useful, or does 0 score lower? Weight 0 was never
trained; it is the named reopen case of `pcqm_c1_lambda_denoise_500k_20261219`.

**One change.** `lambda_denoise` 0.1 -> 0. Everything else is the stored local run: same M1 / M2 files (seeds 45, 46),
C1 seed 42, batch 256, 20 passes, FP32, compiled forward, RTX 5060, torch 2.7.1.

**Control.** The stored local C1 at weight 0.1, `D:/molgap-artifacts/c1-polar-lambda-20261223/local/polar-s45|s46`.

**Decision line** (`score.py`; dev rows [501000, 550000), K=1, final EMA; per-molecule |error|, new minus control,
mean of both seeds, `block_bootstrap_widest` 95 % interval): **ADOPT_0** if the mean is below 0 and the interval
excludes 0; **KEEP_0.1** if the mean is 0 or above; else **NOT_PROVEN** (0.1 stays). Both seeds must finish 20 passes.

**Limits.** Two seeds; the interval has no seed noise. Dev rows were read many times. Nothing here is about full scale.

**Data.** Train rows [0, 500000), dev rows [500000, 550000). No tail, official valid or test row; nothing is uploaded.

**Budget.** Local card only, about 60 min per seed (stored runs: 58 and 57 min). Order: short start, 45, 46.

This run is also the timing case for the reworked infrastructure; that does not affect the decision line.
