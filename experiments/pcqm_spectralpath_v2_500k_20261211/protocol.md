# SpectralPath-GramNet v2 (Cure Alpha) Step B protocol (local RTX 5060)

Question: v1 (1.42M, smooth rank-3 K3) was fast but failed on overlap (30.4% of molecules), SPD1-5, RMSD and M2, because a rank-3 equivariant Gram cannot
separate symmetric twins. Does a full-rank ReLU Gram K_+, an index-free modal-lift start X0 and a 5-step equivariant refiner (1.434M parameters), trained
against DFT coordinates relabelled to the closest graph automorphism, pass the Gate 2A-v2 gates on 50K dev rows?

Source: `molgap_spectralpath_gramnet_consensus_20261211.md`, Section 6. Baseline: `step0_gate2a_stratified.json` (old Gate 2A, same 5,000-row cohort).

Data: train rows [0, 500000), dev rows [500000, 550000), same verified loader as `pcqm_tgt_neural_dist_500k_20261204`. No protected role is read
(`tail_holdout_v1`, `official_valid`, `test_dev`, `test_challenge`). DFT coordinates are training-only targets; inference is pure 2D.

Step 0 (done): old Gate 2A by automorphism class. Step A-v2 (done): `step_a_v2_verify.py` -> `step_a_v2_report.json`. Step B-v2: one arm `cure_alpha`
(`cure_alpha/config.json`), 50 passes, strict FP32. Gates and the two-layer equivariance contract: `gate2a_v2_cure_alpha_prereg.json`. Final checkpoint = last EMA.
`budget_sha256` in `experiment.json` is the SHA-256 of this file. Gate 2B and any 3D electronic backbone are separate, unauthorized steps.
