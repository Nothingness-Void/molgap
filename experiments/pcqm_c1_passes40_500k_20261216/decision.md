# Decision (2026-12-17): NOT PASS, keep 20 back-end passes

Rule: `protocol.md`. Dev rows 501,000-549,999 (49,000), K=1, final EMA, `block_bootstrap_widest`. Numbers: `result.json`.
All 8 lane-stages finished (40 and 20 passes, both fronts, both seeds) on Kaggle T4. Tail, official valid and test untouched.

| Front | Seed | 20 passes | 40 passes | 40 minus 20 | 95% CI |
|---|---|---|---|---|---|
| heavy-atom | 42 | 92.131 | 92.636 | +0.506 | [+0.028, +1.042] |
| heavy-atom | 43 | 92.204 | 92.173 | -0.031 | [-0.418, +0.349] |
| polar-H | 42 | 89.721 | 90.236 | +0.515 | [-0.199, +1.428] |
| polar-H | 43 | 89.522 | 90.198 | +0.676 | [+0.056, +1.383] |

Two-seed mean: heavy +0.237, polar +0.596 meV. The rule needs both seeds negative with CI upper < 0 and mean <= -1.0 meV: both fronts NOT PASS.
**Doubling the back-end passes does not help; it is slightly worse (three of four runs positive). Keep 20 passes.** No retry.

Limits: the seed moves batch order only, not the backbone init (it comes from the pretrained M2), so the two seeds are
close replicates of each other (20-pass heavy 92.13 vs 92.20). The 40-pass runs use a 40-pass cosine schedule, not a
continuation. Not checked: other learning rates for the longer run.
