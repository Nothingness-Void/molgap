# Blueprint Rank #2 ligand relative E/Z stereo at 100K

**STOP · NEGATIVE_UNDER_CONTRACT.** Three of nine scientific gates passed: `C_real_ez` beat all three controls on overall 50K development MAE, but missed the paired 95% CI upper-bound `< 0` gate on both the 4,062-row E/Z slice and the 31-family matched stereoisomer contrast against every control.

| Arm | Added params | Pass-60 EMA 50K MAE (meV) | 4,062-row E/Z MAE (meV) | 31-family contrast MAE (meV) | Sign acc | Arm wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `A_backbone_zero` | 0 | 148.290 | 165.257 | 278.654 | 18/31 | 3565.873 |
| `B_root_placebo` | 192 | 148.053 | 164.795 | 279.392 | 16/31 | 3568.539 |
| `C_real_ez` | 192 | 146.094 | 164.102 | 281.485 | 16/31 | 3659.207 |
| `D_sign_shuffle_ez` | 192 | 147.453 | 166.878 | 278.737 | 18/31 | 3657.011 |

Kaggle 1 (`nothingnessvoid/molgap-r2-ezstereo-t4x2-100k-20261203-s42` v1) ran on two Tesla T4 GPUs in 2.048 h (7,371 s elapsed, under the 4.5 h cap). All 18 outputs (381,276,720 bytes) plus kernel log passed SHA-256 verification. Full RTX 5060 checkpoint replay reproduced all four pass-60 EMA dev MAEs to `<= 0.000015` meV (max per-row diff `3.34e-6` eV).

| Candidate − reference | Overall 50K ΔMAE [95% CI] (meV) | 4,062-row E/Z ΔMAE [95% CI] (meV) | 31-family contrast ΔMAE [95% CI] (meV) |
|---|---:|---:|---:|
| `C − A` | −2.196 [−3.074, −1.298] | −1.155 [−4.173, +1.877] | +2.831 [−19.612, +26.722] |
| `C − B` | −1.959 [−2.786, −1.089] | −0.693 [−3.635, +2.269] | +2.093 [−20.325, +23.212] |
| `C − D` | −1.360 [−2.215, −0.483] | −2.776 [−5.888, +0.303] | +2.749 [−16.368, +20.964] |

Paired percentile bootstrap used 10,000 resamples with seed 42 (row resampling for 50K overall and E/Z slice; family resampling for the 31 matched families). All mechanical gates passed (B/D flip rates 50.05%/50.27% train and 50.08%/48.37% dev; 23/31 C–D families distinct; idle RTX 5060 smoke 4/4; timing overhead −0.11%/−1.30%/+0.32%, all `< 5%`). Verified numbers live in [inspection_summary.json](evidence/inspection_summary.json); failure-mode attribution lives in [attribution.md](attribution.md).
