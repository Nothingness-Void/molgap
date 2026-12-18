# Decision: polar-H replicate at 500K

Verdict under the frozen rule (protocol.md and both addenda): **NOT REPLICATED** (2 of 4 pairs replicated; the rule needs 3 and no positive difference).
All four pairs finished 50+35+20 passes (polar lanes after one resume each, same config). Numbers: result.json.

| Seed | dev polar-heavy (meV) [95% CI] | sel polar-heavy (meV) [95% CI] | Verdict |
|---|---|---|---|
| 43 | -1.77 [-3.51, -0.28] | -1.68 [-3.03, -0.21] | REPLICATED |
| 44 | -0.51 [-1.86, +0.80] | -1.08 [-2.78, +1.05] | NOT |
| 45 | -1.36 [-2.46, -0.30] | -3.53 [-5.02, -2.00] | REPLICATED |
| 46 | -1.47 [-2.20, -0.75] | -1.10 [-2.99, +0.94] | NOT |

Mean difference: dev -1.28 meV, sel -1.85 meV. All eight point estimates are negative; no block is positive.

Report only:
- Spread across seeds (sd): dev heavy 0.19, polar 0.53; sel heavy 0.63, polar 0.81 meV.
- Average of the 4 chains' predictions: dev heavy 87.66, polar 86.47; sel heavy 103.52, polar 102.03 meV.
- Every polar chain beats the seed-42 heavy short35 chain on sel by 1.7 to 3.4 meV (all CIs below 0). On dev, 2 of 4 do.
- Heavy chains agree with the seed-42 heavy chain on dev (|delta| <= 0.4 meV), so the heavy side is stable; the polar side varies more.

Reading: the direction is consistent (8 of 8 negative), the size is about 1.3 to 1.8 meV, and a single pair cannot always show it. That is below the 3 meV bar used for scale-up planning. The rule was written before the runs, so the verdict stands: polar-H is a small, likely real gain, not a proven one at this size.

Limits: one run per chain per seed; seed changes the backbone init and batch order; claim is about the whole chain (front and back both polar); seed-42 comparisons mix platforms; sel is the local pure-2D rows 600K-650K, not the tail; dev/sel were not used to pick any snapshot.
