# Round 1 analysis: SpectralPath-GramNet v2 (Cure Alpha), 500K / 50 passes, seed 42

All numbers come from `cure_alpha/gate2a_v2_cure_alpha.json` and `cure_alpha/train_log.jsonl` (raw files, read directly).
Checkpoint: `final_ema.pt`, SHA-256 `27ec5e9d5008adf71bcfcc6a8fdff2f37e1b2709b4feab213000f364e4274998`
(same hash in the run dir and in `D:\molgap-artifacts\spectralpath-v2-500k-20261211\retrieved_cure_alpha_20261211\cure_alpha\`).
No protected role was read. Dev = rows [500000, 550000) (50,000 molecules, 24,836 non-automorphic / 25,164 automorphic).

## Verdict

* Pre-registered rule in `eval_v2.py`: **KILL** (reason: `spd4_not_better_than_gate2a_0.2323`; raw served SPD4 = 0.2355).
* Against the mission PASS gates on the RAW (Gate 2A definition) columns: 4 of 9 gates pass (SPD2, clash, overlap, zero-shot M2).
  On the Aut-aligned columns: 8 of 9 gates pass (only SPD1 fails, 0.02275 vs 0.021).
* Not a breakthrough: no speedup claim, params 1.43M, errors not "dramatically" lower.

## Metrics (50K dev, strict FP32, served geometry = refined X)

| metric | gate | raw all | aligned all | raw non-aut | raw aut | aligned aut |
|---|---|---|---|---|---|---|
| SPD1 | 0.021 | 0.02276 FAIL | 0.02275 FAIL | 0.01956 | 0.02580 | 0.02579 |
| SPD2 | 0.035 | 0.03392 ok | 0.03363 ok | 0.02719 | 0.04030 | 0.03973 |
| SPD3 | 0.140 | 0.14464 FAIL | 0.12716 ok | 0.10993 | 0.17762 | 0.14355 |
| SPD4 | 0.225 | 0.23549 FAIL | 0.21032 ok | 0.18992 | 0.27777 | 0.22925 |
| SPD>=5 | 0.460 | 0.47185 FAIL | 0.43678 ok | 0.43044 | 0.50734 | 0.44221 |
| O(3) RMSD | 0.77 | 0.8099 FAIL | 0.7363 ok | 0.6774 | 0.9407 | 0.7943 |
| clash <1.0 A (SPD>=3) | <1e-4 | 6.0e-7 ok | same | 6.4e-7 | 5.7e-7 | |
| clash <1.2 A | (legacy) | 1.2e-6 | | | | |
| overlap <0.3 A (molecules) | <0.5% | 0.006% ok | | 0.000% | 0.012% | |
| zero-shot M2_sigma015 (meV) | 126.0 | 119.89 ok | | 108.64 | 130.98 | |

Secondary, K_+ distances d_+ (no refiner): SPD1 0.01547, SPD2 0.01929, SPD3 0.13166, SPD4 0.21507, SPD>=5 0.43342; M2 on d_+ = 152.9 meV (non-aut 126.4, aut 179.0).

Same-molecule comparison on the fixed 5,000-row cohort (v2 `final_ema.pt` re-evaluated on exactly the Step 0 cohort, no latency/spread; file `D:\molgap-artifacts\spectralpath-v2-500k-202612111_cohort5k\gate2a_v2_cure_alpha.json`):

| stratum | v2 raw SPD1/2/3/4/5+ , RMSD | old Gate 2A SPD1/2/3/4/5+ , RMSD | v2 M2 | old M2 |
|---|---|---|---|---|
| all (5000) | 0.0226/0.0338/0.1436/0.2339/0.4669, 0.811 | 0.0212/0.0396/0.1415/0.2328/0.4581, 0.782 | 120.8 | 125.3 |
| non-aut (2475) | 0.0196/0.0272/0.1100/0.1879/0.4271, 0.683 | 0.0099/0.0182/0.0990/0.1779/0.4074, 0.651 | 111.1 | 106.3 |
| aut (2525) | 0.0255/0.0400/0.1757/0.2769/0.5016, 0.937 | 0.0319/0.0598/0.1821/0.2842/0.5022, 0.909 | 130.4 | 144.0 |

(v2 aligned on the cohort: all 0.0226/0.0335/0.1267/0.2097/0.4330, RMSD 0.736; aut 0.0255/0.0393/0.1426/0.2301/0.4383, RMSD 0.788; non-aut identical to raw. v2 d_+ M2 on the cohort 149.5.)
M1 reference (closed TGT M1 stage, zero-shot into the same M2_sigma015): M1_molmean 112.8 meV, M1_softbin 114.7 meV, i.e. v2 (119.9 on 50K, 120.8 on 5K) is NOT better than the 2D-learned M1 front end; it beats only old Gate 2A (125.3).

Step 0 reference (old Gate 2A, 5K stride-10 cohort, raw) as first quoted:
all 0.0212/0.0396/0.1415/0.2328/0.4581, RMSD 0.782, M2 125.3; non-aut 0.0099/0.0182/0.0990/0.1779/0.4074, RMSD 0.651, M2 106.3; aut 0.0319/0.0598/0.1821/0.2842/0.5022, RMSD 0.909, M2 144.0.
Reading (same cohort, confirmed): v2 is much better on the automorphic stratum (M2 131.0 vs 144.0, SPD1/SPD2 about 20-33% lower) but WORSE than the old model on the
non-automorphic stratum, mostly at short range (SPD1 0.0196 vs 0.0099, SPD2 0.0272 vs 0.0182, M2 108.6 vs 106.3). Overall M2 119.9 vs 125.3 (-4.3%).
The M2 gain is therefore carried by the automorphic half.

## 4-permutation M2 spread (800 molecules, 400/stratum, 4 random atom+bond relabellings; range = max-min, meV)

| stratum | v2 p50 / p90 / p99 | Step 0 old Gate 2A p50 / p90 / p99 |
|---|---|---|
| automorphic | 0.0015 / 14.8 / 70.0 (max 191.3) | about 5.8 / 65 / 219 |
| non-automorphic | 0.0005 / 0.0024 / 0.011 | about 0.0005 / 0.0005 / 0.003 |
| all | 0.0005 / 1.18 / 43.6 | |

Repeat-run noise floor (same permutation, rerun): aut p99 23.5 meV (old: about 168), non-aut p99 0.004 meV.
Both spreads use the same seeded 400+400 stratified subset of the same 5K cohort, so they are comparable. Index leak is removed (p90 about 4.4x lower, p99 about 3.1x lower); the residual aut spread is the distributional (random R) lift of Dev 2, as disclosed.

## Cost

| item | value |
|---|---|
| params | 1,434,371 (encoder 1,419,417 + 5-step refiner 14,954) |
| dev strict-FP32 latency (median) | 0.0546 ms/mol (gate 0.080 ok) |
| N=15/19/24/31/32/33/50 | 0.0505 / 0.0685 / 0.0960 / 0.1513 / 0.1606 / 0.2131 / 0.4068 ms/mol |
| training wall time | 4720 s (1.31 h) = sum of `pass_seconds + eval_seconds` over 50 passes (train-only sum 4615 s); about 92 s/pass after pass 1 (108 s); end-to-end incl. data prep and final eval about 1.9 h (run-dir file times 03:33 to 05:28) |
| peak VRAM | 0.89 GB (max over all 50 passes), peak RSS 6.6 GB |
| mutated_pos max diff / deterministic repeat diff | 0.0 / 0.0 |

## Root cause: unstable first 11 passes, then a clean but under-trained run

`train_log.jsonl` (pre-clip `grad_norm`, `train_x_dist`, dev20 SPD1):

| pass | lr | grad_norm | train_x_dist | dev20 SPD1 / SPD4 |
|---|---|---|---|---|
| 2 | 1.0e-3 | 169.5 | 0.332 | 0.113 / 0.352 |
| 3 | 1.0e-3 | 2.5 | 0.375 | 0.283 / 0.648 (jump back) |
| 4 | 9.99e-4 | **4685** | 0.378 | 0.208 / 0.472 |
| 5 | 9.96e-4 | 300 | **1.28e8** | 0.280 / 0.584 |
| 7-10 | 9.8e-4..9.5e-4 | 60-170 | 0.24 | 0.105-0.132 / 0.34-0.36 |
| 11 | 9.30e-4 | 1.7 | 0.207 | 0.101 / 0.332 |
| 12 | 9.12e-4 | 2.2 | 0.150 | 0.057 / 0.295 (overlap rate falls to 0) |
| 20 | 7.1e-4 | 1.6 | 0.120 | 0.0264 / 0.2515 |
| 30 | 3.85e-4 | 1.5 | 0.104 | 0.0237 / 0.240 |
| 50 | 1.0e-6 | 0.6 | 0.0932 | 0.0229 / 0.237 |

* Warm-up was only 2 passes to peak lr 1e-3; the run was in a loss-spike regime (grad norm up to 4685, X-layer loss 1.28e8, dev metrics worse than pass 2)
  during passes 3-11, and only from pass 12 did it train normally. About 22% of the budget was spent recovering. After that the curve is smooth and still falling
  while lr decays, i.e. the final model is under-trained, not capacity-capped (train x_dist 0.093 and still decreasing at lr 1e-6 tail).
* The refiner X is worse than the K_+ distances at short range (SPD1 0.0228 vs 0.0155, SPD2 0.0339 vs 0.0193): the X layer loses bond-length precision that
  K_+ already has. That is the stratum where v2 trails the old model (non-aut SPD1/SPD2).
* The raw-vs-aligned gap (SPD4 0.2355 vs 0.2103, RMSD 0.810 vs 0.736) is the Dev 2 / label-permutation effect on automorphic molecules; it is the reason the raw gates fail.

## Decision-gate input

Not a clean PASS (raw gates fail by 3-8%), and not a final KILL of the idea: one dominant, fixable single mechanism (optimizer instability early in training, reducing effective
training to about 39 passes) is visible in the raw log. Round 2 is warranted (see `v2r2` directory if created).

## Extra diagnostic: spectral mass beyond rank 3 (5K cohort, K_+ eigenvalues, `rank3_mass.json`)

Share of trace(K_+) outside the top-3 modes: all mean 3.9% (p90 7.4%, p99 11.1%); non-aut mean 2.7% (p99 8.0%); aut mean 5.1% (p99 12.1%).
A rank-3 X cannot reproduce that mass, so d_+ is not a strict lower bound for X; the old model reaches non-aut SPD1 0.0099 on the same molecules, so the 0.0196 of v2 is not a rank-3 floor. The X layer, not K_+, is where short-range accuracy is lost.
