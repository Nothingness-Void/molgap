# DeMol-CIN uniform stochastic depth 500K

Kaggle3 (`nvoid912`) uses the registered simultaneous two-arm preflight. The [100K controlled result](../pcqm_demol_droppath_100k_20261125/closure_v1/decision.md) nominated uniform 0.10.

Both arms use an FP32-exact compact CSR dataset and per-batch cached context. This run replaces `pcqm-demol-droppath-500k-20261126-s42`, which ended with `STOP_FOR_COST`.

Freeze DeMol-CIN and vary uniform per-molecule residual DropPath from 0.00 to 0.10. Both arms use fixed 500K, FP32/no TF32, seed 42, BS128, 60 passes, 234,360 updates, 29,998,080 presentations, AdamW 0.001 with WD 0.05, four-pass warmup and cosine to pass 60. Keep primary EMA 0.999 and auxiliary EMA 0.9999.

Use up to three 9.5-hour T4x2 allocations for the same logical run. Resume from each arm's native checkpoint with the original optimizer, sampler cursor, RNG and EMA states. Only fixed train and internal development are opened.

The primary gate is main EMA MAE at pass 60 on the exact aligned development rows. Require candidate minus control <= -3.0 meV, paired 95% upper bound below zero with 2,000 row-bootstrap draws, and candidate native EMA give-back below 1.0 meV. Preserve best-EMA and native cap/cost separately.
