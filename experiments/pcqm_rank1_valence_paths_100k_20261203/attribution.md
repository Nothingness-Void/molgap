# Mechanical attribution

| Field | Finding |
|---|---|
| RML failure mode | `endpoint_regression`. J regressed against B0 by +6.059 meV overall [5.127, 6.983], and its overall paired intervals against F and S also excluded zero on the worse side. |
| Matched exposure | All arms shared the frozen backbone initialization, seed 42, FP32, 100,000 training rows, and 60 passes. Each completed 23,700 updates and 6,000,000 sample presentations. Each path arm added 8,387 parameters. |
| Live train MAE | Pass 1 → 60 in eV. B0 0.468 → 0.071, F 0.505 → 0.080, S 0.533 → 0.081, J 0.504 → 0.083. |
| Pairing control | J − S was +0.605 meV [−3.650, 4.867] on the registered non-aromatic macro. The largest cell, unsaturated cyclic, had +5.894 meV [2.849, 8.937]. |
| Mechanism | `insufficient_evidence` for optimization or generalization cause, for when the dev difference emerged, and for a saturated-acyclic benefit. Training MAE uses live weights and dev MAE uses the pass-60 EMA. |
| Disposition | Stop the typed endpoint-product branch at 100K. |
