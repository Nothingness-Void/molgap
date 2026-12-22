# Two C1-only change sets on the accepted 500K chain (frozen 2026-12-22, before any result)

Question: does a zero-initialised structure bundle, or a recipe bundle, improve C1 over the same C1 without it?
Both lanes: M1 heavy frozen (its own dropout unchanged), M2 init seed 43, C1 20 passes batch seed 42, Kaggle T4 fp32.
Control: stored m2s43 B (same M1, M2, seed, platform). Read: single-draw dev rows [501000,550000), score.py.

- structure (addons.py): sigmoid edge gates and degree scaler in every back-end attention (node aggregation only),
  predicted-distance centrality and RWSE16 added to node inputs at block 0. All added weights zero; step 0 identical
  (check_cpu.py).
- recipe: back-end input dropout 0; train batch members re-drawn each pass, batches stay size-sorted.

Rule per lane (stricter than for a single change): delta <= -1.5 meV and 95 % upper < 0 -> replicate on another M2
seed and ablate; delta > -0.5 -> drop the whole bundle (no item-by-item rescue); else not resolved.
For structure, ADDON_WEIGHTS in the log tells whether the new weights left zero; if they did not, a null means untrained.
Sources: ../../ (ROUTES_20261222b.md on branch newarch_research): EGT gates/scalers, GPS++ centrality and RWSE,
Graphormer input dropout 0. Their gains are against weaker baselines and are not expectations.
500K memorises strongly, so this screen favours regularisers over capacity; no full-scale claim follows from it.
