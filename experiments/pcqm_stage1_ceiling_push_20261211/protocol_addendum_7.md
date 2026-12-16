# Addendum 7 — cross-fitting screen (written 12-12 before any run)

Hypothesis: the back half C1 is trained on front outputs from a front that saw the same rows (frozen C1 gap MAE 53.6 meV on training rows with an in-sample front, 75.7 with an unseen front, 91 on dev). Training C1 on out-of-fold front outputs removes that mismatch.

Design (local, half scale, base 64-bin front, same recipe both arms, seed 42):
- Front A = existing n250k front (trained on rows [0, 250K)). Front B = new front, same recipe, trained on rows [250K, 500K).
- C1 trains on rows [0, 250K), 40 passes (same sample count as the 20-pass 500K recipe), initialised from M2.
  - control arm: frozen front A (saw those rows).
  - crossfit arm: frozen front B (never saw those rows).
- Scoring: dev gap MAE (K=1) of each C1 arm deployed with front A and with front B (both unseen on dev). Primary = per-row mean of the two deployments.

Gate: crossfit − control primary dev gap ≤ −1.5 meV and the paired bootstrap 95% CI upper bound < 0. Pass: scale the idea (fine fronts, full rows, Kaggle). Fail: close the route; record the number.
No tail rows, no official test, dev used only for scoring.
