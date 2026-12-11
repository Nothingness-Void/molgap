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

## Round 2 revision (single mechanism: X-layer refinement stability and depth)

Round 1 (`pcqm_spectralpath_v2_500k_20261211`, SHA-256 of final_ema.pt 27ec5e9d...4998) ended KILL under the unchanged rule (raw SPD4 0.2355 vs 0.2323).
Evidence for the mechanism (raw logs, `round1_analysis.md`): X-layer loss exploded to 1.3e8 at pass 5 and grad norm reached 4685 at pass 4; the X layer is
worse than d_+ in every SPD bucket (SPD1 0.0228 vs 0.0155), and non-automorphic SPD1/SPD2 are about 2x worse than the old Gate 2A on the same 5K molecules.
Change (nothing else): the refiner uses 8 steps (was 5) and each pair-step radial coefficient is bounded by 2.0 * tanh(r / 2.0) (Angstrom, identity slope at 0, no new parameters).
Unchanged: encoder (1,419,417 params), K_+ layer, lift, losses, optimizer, lr/warm-up schedule, 50 passes, seed 42, data, gates, KILL rule (served geometry = X, raw columns, SPD4 < 0.2323), no early stopping.
Preflight (`preflight_r2_report.json`): 1,440,233 params (refiner 20,816), strict FP32 dev 0.0573 ms/mol, N=50 0.487 ms/mol, mutated_pos 0, K_+ and parameter-gradient equivariance pass, 5K smoke (20 passes) converges with no non-finite values and overlap 0.1%.
No Round 3 will be run whatever the outcome.
