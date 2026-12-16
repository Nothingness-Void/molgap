# Addendum 8 — cross-fit screen: scoring and mirror fold (written 12-12, before any C1 arm finished)

Addendum 7 gate is unchanged: crossfit − control ≤ −1.5 meV and paired bootstrap 95% CI upper < 0.
This addendum fixes how the number is built.

1. Scoring: each C1 arm is scored with front A and with front B on the 50K dev set (4 combinations). Per molecule, the arm's error is the mean of the two deployments. The verdict uses paired bootstrap on crossfit − control.
2. Mirror fold: two more arms train on rows [250K, 500K): mirror_crossfit uses front A (unseen rows), mirror_control uses front B (seen rows). Same scoring. Final number = mean of the main and mirror differences, CI by paired bootstrap over the concatenated per-molecule differences. This removes the front A vs front B quality gap from the comparison.
3. Normalization: mirror arms compute label statistics from their own training rows only. Main arms use the 500K-row statistics (already running); the difference is recorded, not used for the gate.
4. Decision on one seed: a main-fold miss alone does not close the route. Close only if the main+mirror mean misses the gate. A mean between −1.5 and −0.5 meV with CI upper < 0 earns one more seed pair before closing.
5. Pass → scale the idea (fine / half_fine fronts, more rows, Kaggle account 1, Opus check before submit).
