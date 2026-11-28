# Decision

The reviewed outcomes for Kaggle1 run `pcqm-geco-2d-100k-20261128-s42` (`v1`) are `geco_2d` = `NEGATIVE_UNDER_CONTRACT` and the same-job control `pair_update_norm` = `CLOSED`. The candidate missed the [nomination gate](protocol.md).

- On 50,000 aligned development rows, selected EMA 0.999 gap MAE was **167.736323 meV** for `geco_2d` and **139.440192 meV** for `pair_update_norm`. The paired delta was **+28.296130 meV**, with a 95% paired bootstrap CI of **[+27.052424, +29.486367] meV** from 2,000 draws.
- Report-only `tail_holdout_v1` MAE across 128,606 rows was **185.231164 meV**, **+31.525445 meV** versus the 100K base at **153.705731 meV**.
- Development residual Pearson correlations were **0.732152** with `pair_update_norm` and **0.701809** with `demol_cin`. Adding `geco_2d` at 10% weight worsened the two-expert blend from **128.400027 meV** to **128.524559 meV**.
- Measured Tesla T4 process wall time through the training endpoint was 6,300.265 s for `geco_2d` and 9,579.808 s for `pair_update_norm`.

**Failure-mode attribution.** The +28.3 meV regression at 100K is consistent with underfitting chemical topology when canonical 1-WL sequence convolution and multiplicative gating replace graph-wide pair attention. Residual correlations of 0.70–0.73 accompanied negative ensemble lift at the tested weight. The backbone comparison also differs in initialization and parameter count.

Evidence comes from the saved v1 strict diagnosis, the offline `geco_2d` and `base-100k-s43` tail reports dated 2026-11-28, and the supplied development blend diagnostic.

Strict acceptance stopped with `SCIENTIFIC_CONTRACT_MISMATCH` on `runtime_certificate_scope`. Formal closure remains pending.
