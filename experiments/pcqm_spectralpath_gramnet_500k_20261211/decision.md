# Decision: SpectralPath-GramNet Gate 2A-v2 (500K)

- **Experiment**: `pcqm_spectralpath_gramnet_500k_20261211`
- **Verdict**: **`STOP` (`NEGATIVE_UNDER_CONTRACT`)**; preregistered rule result `KILL`
- **Closed on**: `2026-12-11`
- **Protected roles**: `tail_holdout_v1`, `official_valid`, `test_dev` and `test_challenge` were never read. Dev rows [500000, 550000) were scored once with the last EMA; no pass or checkpoint was picked on them.
- **Run**: local RTX 5060, one arm, seed 42, 50 passes, 0.955 h measured pass wall, strict FP32 eval, 1,419,417 parameters, pure-2D invariance exact (`mutated_pos_max_abs_diff` 0.0), batch-256 dev-median latency 0.0434 ms/mol (valid).

## Measured outcome (50K dev rows, final EMA)

| Metric | Measured | Gate |
|---|---:|---|
| SPD1 / SPD2 MAE (A) | 0.0607 / 0.1053 | 0.021 / 0.035 |
| SPD3 / SPD4 MAE (A) | 0.1571 / **0.2378** | 0.140 / 0.225, and SPD4 must beat Gate 2A (0.2323) |
| SPD5+ MAE (A) | 0.4783 | 0.46 |
| Overlap molecule rate (< 0.3 A) | **30.37%** | KILL if > 1% |
| Zero-shot M2 gap MAE | **144.80 meV** | KILL if > 140.15 |

Kill reasons recorded by the evaluator: `spd4_not_better_than_gate2a_0.2323`, `coordinate_collapse_overlap_gt_1pct`, `zero_shot_m2_worse_than_expected_d_m1`.

## Failure-mode attribution

- **Twin collapse.** 30% of dev molecules have two atoms placed within 0.3 A. A spectral (Gram-matrix) coordinate map gives automorphic atoms the same embedding, so symmetry-equivalent atoms land on top of each other. SPD1/SPD2 errors (0.061 / 0.105 A) are 3x the Gate 2A level for the same reason: bonded or near neighbours collapse. The later `spectralpath-v2` run, which broke these ties, removed the collapse (overlap 0.006%), which supports the label; no controlled ablation inside this experiment isolates it (`discriminator_missing`).
- **Downstream.** Zero-shot M2 at 144.80 meV is worse than M2 on expected M1 distances (140.15), so the coordinates are not usable as a distance source.
- **Limits.** One seed, one schedule, no same-job comparator; effect size and interval are `null`.

Closes SpectralPath-GramNet v1 at 500K. The Gate 2A reference stays the direct coordinate-generator result (`pcqm_beyond_tgt_coord3d_500k_20261210`).
