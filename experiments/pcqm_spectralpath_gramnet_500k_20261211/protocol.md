# SpectralPath-GramNet Step B / Gate 2A-v2 protocol (local RTX 5060)

Question: can a 1,419,417-parameter pure-2D sparse bond+atom network that writes a smooth rank-3 PSD Gram K3 (exact spectral
adjoint, reflection-even path-Gram losses) beat the borrowed 4.45M Gate 2A coordinate generator on 50K dev geometry
(especially SPD=4: 0.2323 A -> <= 0.225 A) at < 0.080 ms/mol, with zero-shot M2 <= 126 meV?

Source: three-way consensus blueprint `molgap_spectralpath_gramnet_consensus_20261211.md` (Sections 3-4).

Data: train rows [0, 500000), dev rows [500000, 550000), same verified `FIXED_SHA` / `SDF_SHA` loader as
`pcqm_tgt_neural_dist_500k_20261204`. No protected role is read (`tail_holdout_v1`, `official_valid`, `test_dev`, `test_challenge`).
DFT coordinates are training-only targets (O(3)-invariant losses only); inference is pure 2D (no RDKit, no ETKDG, no `pos`).

Step A (done before this file is used): `step_a_verify.py` -> `step_a_report.json` (params, FP64 gradcheck + stress, equivariance,
latency, cold prep). Step B: one arm `gate2a_v2` (`gate2a_v2/config.json`), 50 passes, strict FP32, TF32 off, batch 256.
Pre-registered gates: `gate2a_v2_prereg.json`. Final checkpoint = last EMA; dev rows never select a pass or checkpoint.
`budget_sha256` in `experiment.json` is the SHA-256 of this file. Gate 2B is a separate, unauthorized step.
