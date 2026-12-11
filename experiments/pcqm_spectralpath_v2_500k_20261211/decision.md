# Decision: SpectralPath v2 Cure Alpha, Round 1 (500K)

- **Experiment**: `pcqm_spectralpath_v2_500k_20261211`
- **Verdict**: **`STOP` (`NEGATIVE_UNDER_CONTRACT`)**; preregistered rule result `KILL`
- **Closed on**: `2026-12-11`
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev` and `test_challenge` were never read. Dev rows [500000, 550000) were scored once with the last EMA; no pass or checkpoint was picked on them.
- **Run**: local RTX 5060, one arm, seed 42, 50 passes, 1.297 h measured pass wall, strict FP32 eval, 1,434,371 parameters. Full analysis: `round1_analysis.md`.

## Measured outcome (50K dev rows, raw served coordinates)

| Metric | Measured | Gate |
|---|---:|---|
| SPD1 / SPD2 MAE (A) | 0.02276 / 0.03392 | 0.021 / 0.035 |
| SPD3 MAE (A) | 0.14464 | 0.140 |
| **SPD4 MAE (A)** | **0.23549** | 0.225, and must beat Gate 2A (0.2323) |
| SPD5+ MAE (A) | 0.47185 | 0.460 |
| Clash < 1.2 A / overlap < 0.3 A | 1.2e-6 / 0.006% | pass |
| Zero-shot M2 gap MAE | 119.89 meV | pass (under 126.0) |

The only KILL reason is `spd4_not_better_than_gate2a_0.2323`. On the automorphism-aligned columns 8 of 9 gates pass (SPD1 fails), but the preregistered rule scores the raw served geometry, so the alignment does not change the verdict. Zero-shot M2 (119.89 on 50K; 120.8 on the 5K cohort) beats Gate 2A (125.3 on that cohort) but not the 2D-learned M1 front end (112.8 to 114.7 meV).

## Failure-mode attribution

- **Twin collapse was cured; far-range geometry was not.** Overlap fell from 30.37% (v1) to 0.006%, but SPD3/SPD4 stay near the Gate 2A level (0.145 / 0.235 vs 0.142 / 0.232). Errors concentrate in the automorphic stratum (SPD4 0.278 vs 0.190 non-automorphic).
- **Training was unstable early.** `grad_norm` reached 4685 at pass 4 and the X loss 1.3e8 at pass 5; the run only became healthy from about pass 12 (Round 2 shows the same fault, worse).
- **Limits.** One seed; the comparator (Gate 2A) comes from another experiment, so effect size and interval are `null`.

Round 2 (`pcqm_spectralpath_v2r2_500k_20261211`) was the only follow-up.
