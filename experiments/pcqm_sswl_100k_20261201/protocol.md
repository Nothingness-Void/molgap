# Independent SSWL 100K paired screen

Does the second bond-local aggregation axis reduce held-out gap MAE when both
arms already have shortest-path, diagonal and global graph information? The
ablation follows the mechanism tested in Zhang et al. (ICML 2023, Table 3).
The six-layer PCQM implementation has width 16 and a shared initialization for
all common weights. The dual arm alone has six second-axis projections.
Both arms use ordered node pairs, bond-conditioned sums, diagonal broadcasts,
a graph-mean broadcast, and masked diagonal and pair means for scalar readout.

Train on source indices 0–99,999 from `kaseichou/pcqm4mv2-ogb-fixed-100k-v1`
(manifest SHA-256 `1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d`).
The 100K mirror's development role starts at 100,000. The requested development
indices 500,000–549,999 therefore come from shard 0010 of
`kaseichou/pcqm4mv2-ogb-fixed-500k-scnet-v1` (manifest SHA-256
`630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`).
Only those three pinned shards may be opened. Use atom and bond attributes
and topological distances. The target is the PCQM4Mv2 B3LYP gap in eV.

Use seed 42, FP32, 60 full passes per arm, batch size 128, fused AdamW
(peak LR 0.001 and weight decay 0.01), one-pass linear warmup then cosine decay,
MAE loss and weight EMA 0.999 per update. Hold split, initialization of common
weights and batch ordering fixed across arms. Evaluate the EMA after each pass.
Primary effect is dual minus single EMA MAE at pass 60. Report the paired
row-bootstrap 95% interval (2,000 resamples, seed 42) and best-pass MAEs.
An interval entirely below zero supports the second-axis benefit at this
scale, entirely above zero favors the control, and overlap is inconclusive.
This screen tests a mechanism at 100K and one seed.

Budget is one private Kaggle2 T4 session. The local launch gate requires an
estimated total under six hours and both FP32 invariance checks below 1e-5.
Save each arm's best and final EMA checkpoints, aligned predictions, pass log
and summary. No official valid, test or tail holdout access.

[Zhang et al., ICML 2023](https://proceedings.mlr.press/v202/zhang23k.html)
