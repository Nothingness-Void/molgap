# Decision: SpectralPath v2 Cure Alpha, Round 2, 8-step bounded refiner (500K)

- **Experiment**: `pcqm_spectralpath_v2r2_500k_20261211`
- **Verdict**: **`STOP` (`NEGATIVE_UNDER_CONTRACT`)**; preregistered rule result `KILL`
- **Closed on**: `2026-12-11`
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev` and `test_challenge` were never read. Dev rows [500000, 550000) were scored once with the last EMA; no pass or checkpoint was picked on them.
- **Run**: local RTX 5060, one arm, seed 42, 50 passes, 1.446 h measured pass wall, strict FP32 eval, 1,440,233 parameters, batch-256 dev-median latency 0.0569 ms/mol. Full analysis: `round2_analysis.md`.

## Measured outcome (50K dev rows, raw served coordinates)

| Metric | Round 2 | Round 1 | Gate |
|---|---:|---:|---|
| SPD1 / SPD4 MAE (A) | 0.498 / 2.037 | 0.0228 / 0.2355 | 0.021 / 0.225 |
| SPD5+ MAE (A) | 3.949 | 0.472 | 0.460 |
| Clash < 1.2 A | 4.2% | 1.2e-6 | KILL if > 2% |
| Overlap molecule rate | 3.85% | 0.006% | KILL if > 1% |
| Zero-shot M2 gap MAE | 704.65 meV | 119.89 meV | KILL if > 140.15 |

Kill reasons: `spd4_not_better_than_gate2a_0.2323`, `clash_rate_gt_2pct`, `coordinate_collapse_overlap_gt_1pct`, `zero_shot_m2_worse_than_expected_d_m1`.

## Failure-mode attribution

- **Training diverged from the first pass.** Pre-clip `grad_norm` was 1.4e14 at pass 1 and 2.4e14 at pass 2 and kept spiking (9.4e13 at pass 6, 1.1e10 at pass 30). Clipping at 1.0 turned the updates into direction-only steps, so no NaN appeared but nothing was learned.
- **The Round 1 diagnosis was wrong or incomplete.** Eight refiner steps made the fault worse than five. The 5K preflight smoke (20 passes) was clean and did not predict the 500K failure. The K-layer distances also degraded (M2 on `d_+` 350.5 meV), so the cause is upstream of the refiner.
- **Not separated here.** Two candidate causes in `round2_analysis.md` (eigenvector-adjoint gradients through near-degenerate spectra in the K_+ layer, or the unchanged lr 1e-3 / 2-pass warm-up interacting with the deeper unrolled refiner) were not separated by any run; no diagnostic was run (`discriminator_missing`).
- **Limits.** One seed; no same-job comparator, so effect size and interval are `null`.

Closes the SpectralPath v2 line at 500K under this contract.
