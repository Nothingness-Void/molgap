# Decision: Beyond-TGT Route 2 Gate 2A, Direct 2D-to-3D Coordinate Generator (500K)

- **Experiment**: `pcqm_beyond_tgt_coord3d_500k_20261210`
- **Verdict**: **`STOP` (`NEGATIVE_UNDER_CONTRACT`)**; Gate 2A rule result `KILL` (preregistered in `gate2a_prereg.json`)
- **Closed on**: `2026-12-11`
- **Inference contract**: pure-2D (`mutated_pos_max_abs_diff` 0.0, 4,448,979 parameters, strict-FP32 batch-256 dev-median 0.1196 ms/mol, latency run valid).
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev` and `test_challenge` were never read. Dev rows [500000, 550000) were evaluated once with the last EMA; no pass or checkpoint was chosen on them.
- **Run**: local RTX 5060, one arm, seed 42, 50 passes, 2.426 h measured pass wall. D0' (CPU, descriptive, no threshold) ran first: `d0_prime_report.json`.

## Measured outcome (50K dev rows, final EMA)

| Metric | Measured | Gate rule | Result |
|---|---:|---|---|
| SPD3 MAE (A) | 0.1417 | KILL if > 0.1441 (M1 0.1310 x 1.10) | within 10%, not a kill |
| **SPD4 MAE (A)** | **0.2323** | KILL if > 0.2265 (M1 0.2059 x 1.10) | **KILL (+12.8% vs M1)** |
| SPD1 MAE (A) | 0.0212 | PASS if < 0.035 | pass |
| Clash rate (d < 1.2 A, SPD >= 3) | 6.9e-6 | KILL if > 2% | pass |
| Overlap molecule rate (< 0.3 A) | 0.11% | KILL if > 1%; PASS if <= 0.1% | not a kill; just over the PASS line |
| Zero-shot M2 gap MAE | 126.20 meV | KILL if > 140.15; PASS if <= 126.61 | pass |

The only KILL trigger is SPD4. SPD3 is 8.2% worse than M1 and SPD1/SPD2 are tighter than M1 in places, but the preregistered rule needs both SPD3 and SPD4 inside +10% and a match of M1 to reach PASS. Gate 2B (electronic backbone on generated coordinates) was never authorized and is not run.

## Failure-mode attribution

- **Long-range geometry is the weak part.** Error rises with topological distance (SPD1 0.021, SPD3 0.142, SPD4 0.232, SPD5+ 0.461 A). The generator is competitive at short range and falls behind M1 where flexible conformers dominate. This fits the registered alternative that mean regression averages conformers; no ablation here separates it from the others (`comparator_missing`).
- **Zero-shot M2 did not fail.** 126.20 meV is under both the 140.15 expected line and the 126.61 MDS line, so the downstream use was not the blocker. The stop comes from the preregistered distance gate alone.
- **Limits.** One seed, one 50-pass schedule, no same-job M1 comparator (M1 numbers come from the earlier TGT contract), so effect size and confidence interval are `null`. The route is closed at this scale and mechanism, not proven impossible.

Closes the direct coordinate-generation route at 500K under this contract; the TGT two-stage pipeline stays the reference.
