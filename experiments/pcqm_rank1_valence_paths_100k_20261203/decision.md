# Blueprint Rank #1 typed valence paths at 100K

**STOP · NEGATIVE_UNDER_CONTRACT.** Both registered non-aromatic macro contrasts missed the −3.0 meV gate and both upper confidence bounds exceeded zero.

| Arm | Pass-60 EMA MAE (meV) | Best observed dev (meV @ pass) | Train s/pass | Arm wall (s) |
|---|---:|---:|---:|---:|
| B0_backbone | 149.041 | 149.041 @ 60 | 60.731 | 3670.440 |
| F_endpoint_sq | 152.521 | 152.521 @ 60 | 58.989 | 3565.545 |
| S_cross_perm | 152.217 | 152.217 @ 60 | 58.972 | 3563.941 |
| J_endpoint_prod | 155.099 | 155.099 @ 60 | 61.207 | 3698.448 |

The trainer evaluated dev at pass 60 only. Arm wall spans the first pass start through the arm summary. Kernel 149210877 v2 ran on Kaggle 3 with two Tesla T4s and took 2.059721 h from GPU allocation through the paired decision.

| Candidate − reference | Overall ΔMAE [95% CI] (meV) | Non-aromatic 2×2 macro ΔMAE [95% CI] (meV) |
|---|---:|---:|
| J − F | +2.578 [1.630, 3.555] | +0.592 [−3.723, 5.284] |
| J − S | +2.882 [1.956, 3.805] | +0.605 [−3.650, 4.867] |
| J − B0 | +6.059 [5.127, 6.983] | +0.418 [−3.626, 4.565] |
| S − F | −0.304 [−1.263, 0.671] | −0.012 [−4.926, 4.901] |
| S − B0 | +3.177 [2.259, 4.088] | −0.186 [−4.662, 4.502] |
| F − B0 | +3.481 [2.548, 4.435] | −0.174 [−5.521, 5.068] |

| Non-aromatic cell | Rows | J − F (meV) | J − S (meV) | J − B0 (meV) |
|---|---:|---:|---:|---:|
| Unsaturated, acyclic | 821 | +3.762 | +3.612 | −18.066 |
| Unsaturated, cyclic | 7578 | +6.606 | +5.894 | +2.854 |
| Saturated, acyclic | 344 | −9.319 | −11.094 | +7.740 |
| Saturated, cyclic | 3969 | +1.320 | +4.006 | +9.144 |

All four arms completed 60 passes with the pinned backbone initialization and finite predictions on dev rows [500000, 550000). The verifier reproduced the registered macro and overall estimates using paired row resampling with 10,000 draws and seed 42. [Verified evidence](evidence/verified_evidence.json) retains checkpoint hashes, label provenance, and per-cell intervals. [Attribution](attribution.md) records the endpoint failure.
