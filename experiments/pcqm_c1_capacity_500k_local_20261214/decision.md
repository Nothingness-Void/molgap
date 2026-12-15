# Decision (2026-12-16)

Rule: `protocol.md`. Both seeds scored on dev rows [501000, 550000), 49,000 rows, block-widest bootstrap. No tail, no official valid.

| Seed | Control meV | Big meV | Delta (big - control) | 95% CI | Verdict |
|---|---|---|---|---|---|
| 42 | 99.002 | 97.568 | -1.434 | [-2.739, -0.056] | BELOW_GATE |
| 43 | 99.286 | 97.106 | -2.180 | [-3.516, -0.959] | PASS |
| mean | 99.144 | 97.337 | -1.807 | | both negative, mean <= -1.0 |

**Verdict: PASS** (seed-43 rule: two-seed mean <= -1.0 and both seeds negative).

Parameters: control 5,886,945, big 23,898,861 (4.06x). Time per pass about 1.5x (seed 43: 468 s vs 313-347 s).

Fit reading (seed 43): train-slice MAE control 75.5, big 60.7; generalisation gap (dev - train slice) 23.8 vs 36.4. Big memorises more, and still wins on dev. Seed 42 gave the same shape (22.4 vs 35.8).

Caveats:
- Found 2026-12-16: the back-end's backbone is built under a fixed seed 42 (`shaped_model.py`, `shaped_backbone`), so seeds 42 and 43 share the backbone init. They differ in head init, batch order and dropout only. The two seeds are real training-noise replicates, but they do not sample backbone init noise. The 1.33 meV init range may be larger than the seed-to-seed spread seen here; the gain (mean -1.81) is less certain than two independent inits would make it.
- Control here (99.1) is weaker than the production C1 (91.68), so the gain is measured on a weaker recipe. It may shrink on the production recipe.
- Two seeds. Init range at 500K is 1.33 meV; the mean gain (1.81) is above it, the seed-42 gain alone was not.
- Row bootstrap does not include training randomness.

Next (protocol): test big as an ensemble member (CPU, existing predictions), then ask the user about full scale. A wide/deep middle size with DropPath is a candidate, but is not started without a closed-list check.
