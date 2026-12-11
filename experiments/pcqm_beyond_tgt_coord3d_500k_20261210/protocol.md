# Beyond-TGT Route 2 / Gate 2A protocol (local RTX 5060)

Question: can a 4-6M pure-2D network write 3D heavy-atom coordinates that are good enough (geometry and zero-shot M2) to
replace TGT's 64-bin distance histograms? Source: council ruling 2026-12-10, Route 2 (live RML: `lookup coord` = 0).

Data: train rows [0, 500000), dev rows [500000, 550000), same verified `FIXED_SHA` / `SDF_SHA` loader as
`pcqm_tgt_neural_dist_500k_20261204`. No protected role is read. DFT coordinates are training-only; inference is pure 2D
(no RDKit, no ETKDG, no MDS projection, no `pos`).

Pre-registered before training: `d0_prime_estimator.json` (descriptive decomposition, no threshold) and
`gate2a_prereg.json` (PASS / HOLD / KILL rules, M1 references, zero-shot M2 thresholds 126.61 / 140.15 meV).
Final checkpoint = last EMA; dev rows never select a pass or checkpoint.

Budget: local RTX 5060, one arm, `passes` set from the measured smoke s/pass so the run fits 4 h (see `gate2a/config.json`).
`budget_sha256` in `experiment.json` is the SHA-256 of this file. Full 500K training is NOT started by the build turn.
Gate 2B (electronic backbone on generated coordinates) is a separate, unauthorized step.
