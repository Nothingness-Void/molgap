# Blueprint Rank #2 · 100K

- Direct Gap in eV. PCQM4Mv2 train rows [0, 100000), fixed development [500000, 550000).
- Pure-2D FP32 GPTrans `degree_bond_local_pair_update_norm_ema999`. Seed 42. Common frozen initialization. OGB bond features retained.
- Batch size 256, 60 passes, normalized Gap L1, gradient clip 1.0, AdamW peak LR 0.001 and WD 0.05, four-pass warmup, cosine to 0.000001, EMA 0.999.
- Six 32-wide zero-initialized vectors for C=C, C=N, N=N, C=Si, C=P and remaining root element pairs. CPU cache holds signed directed COO contributions. Virtual H and neutral imine lone pairs map to the attached root.

| T4 | Order | Arm | Pair input | Added trainable parameters |
|---|---:|---|---|---:|
| 0 | 1 | A_backbone_zero | Original backbone | 0 |
| 0 | 2 | B_root_placebo | Seed-42 Rademacher per root bond at both root cells | 192 |
| 1 | 1 | C_real_ez | Step 0 ligand-relative cis +1 and trans −1 | 192 |
| 1 | 2 | D_sign_shuffle_ez | Seed-43 permutation of reference signs within each role and root element pair, retaining C's sites and complement parity | 192 |

- Evaluate pass-60 EMA. For each matched variant, use its median prediction and median target over registered rows. Score the absolute predicted-minus-observed Gap contrast per family. Average over the 31 Step 0 families.
- Compare C minus each of A, B and D. Require paired percentile bootstrap 95% upper bound < 0 for family contrast error and for MAE on the 4,062 E/Z rows. Resample families or rows within the corresponding endpoint, 10,000 replicates with seed 42. Require C overall 50K development MAE ≤ each comparator.
- Local speed check uses two full RTX 5060 passes per arm and eight interleaved windows of 16 matched optimizer updates. Each injection arm must stay below 5% median paired step-time overhead.
- Kaggle 1 `nothingnessvoid/molgap-r2-ezstereo-t4x2-100k-20261203-s42`. Kaggle derives the slug from the title, so the staged title uses `EZStereo`. Two Tesla T4 workers, one per GPU. Target about 2.5 wall hours, with a 4.5-hour session cap. Local package held for Pi.
