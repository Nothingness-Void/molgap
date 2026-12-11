# Round 2 analysis: SpectralPath v2 Cure Alpha with 8-step bounded refiner, 500K / 50 passes, seed 42

Source: `cure_alpha/gate2a_v2_cure_alpha.json`, `cure_alpha/train_log.jsonl` (raw). Checkpoint `final_ema.pt` SHA-256
`ec0cf4eeb6f6ac1dcf19503879e872422c7316e5ec200f021ccefcc8189449e1` (identical in run dir and `D:\molgap-artifacts\spectralpath-v2-500k-20261211\retrieved_round2_20261211\cure_alpha\`).
No protected role read. This is the last round (no Round 3).

## Verdict: KILL, much worse than Round 1. The Round 1 diagnosis was wrong or incomplete.

Kill reasons (pre-registered rule, unchanged): `spd4_not_better_than_gate2a_0.2323`, `clash_rate_gt_2pct`, `coordinate_collapse_overlap_gt_1pct`, `zero_shot_m2_worse_than_expected_d_m1`.

## Metrics vs Round 1, old Gate 2A and M1 (50K dev, raw served X unless noted)

| metric | gate | Round 2 | Round 1 | old Gate 2A (5K cohort) |
|---|---|---|---|---|
| SPD1 | 0.021 | 0.4980 | 0.02276 | 0.0212 |
| SPD2 | 0.035 | 0.8390 | 0.03392 | 0.0396 |
| SPD3 | 0.140 | 1.3120 | 0.14464 | 0.1415 |
| SPD4 | 0.225 | 2.0368 | 0.23549 | 0.2328 |
| SPD>=5 | 0.460 | 3.9492 | 0.47185 | 0.4581 |
| O(3) RMSD | 0.77 | 2.3211 | 0.8099 | 0.782 |
| clash <1.0 A | <1e-4 | 1.50e-2 FAIL | 6.0e-7 | |
| clash <1.2 A | | 4.2e-2 | 1.2e-6 | |
| overlap <0.3 A (mol) | <0.5% | 3.85% FAIL | 0.006% | 0.08% |
| zero-shot M2 on d(X), meV | 126.0 | 704.7 | 119.9 | 125.3 (M1 into M2: 112.8 / 114.7) |

Strata (Round 2, raw): non-automorphic SPD1/2/3/4/5+ = 0.491/0.829/1.318/2.040/3.952, RMSD 2.252, M2 676.4; automorphic 0.505/0.849/1.306/2.034/3.947, RMSD 2.389, M2 732.5. Aligned columns equal raw to 3 digits (the error is not a label-permutation effect).
K_+ distances also degraded: d_+ SPD1/2/3/4/5+ = 0.0915/0.1158/0.2631/0.3650/1.1131 (Round 1: 0.0155/0.0193/0.1317/0.2151/0.4334), d_+ M2 350.5 meV. So the damage is NOT confined to the X layer.
4-permutation M2 spread (800 molecules; range p50/p90/p99): aut 0.007/62.0/176.0, non-aut 0.004/0.010/0.026 (not meaningful for a model this far off).

## Cost

| item | value |
|---|---|
| params | 1,440,233 (refiner 20,816) |
| dev strict-FP32 latency | 0.0569 ms/mol; N=15/19/24/31/32/33/50 = 0.063/0.077/0.113/0.182/0.195/0.246/0.484 ms/mol |
| wall time | 5259 s in-loop (sum of pass+eval seconds) |
| peak VRAM | 1.02 GB |

## What happened (raw log)

* Training diverged from the first pass and never recovered: pre-clip `grad_norm` was 1.4e14 at pass 1 and 2.4e14 at pass 2, `train_x_dist` 42.3 at pass 2; later passes keep spiking
  (grad_norm 9.4e13 at pass 6, 2.3e11 at pass 20, 1.1e10 at pass 30; train_x_dist 20.6 at pass 10, 17.0 at pass 20). dev20 SPD1 oscillates 0.33 to 9.3 across passes; final train_x_dist 1.366, dev20 SPD4 2.03.
  Gradient clipping (1.0) turns these into direction-only updates, which is why the run did not produce NaN but also did not learn.
* Round 1 had the same disease in milder form (grad_norm 4685 at pass 4, X loss 1.3e8 at pass 5, healthy only from pass 12). Round 2 made it far worse: it never reached a healthy phase.
* The 5K preflight smoke (20 passes, same lr/warm-up) was clean (max grad_norm 64, final overlap 0.1%) and therefore did not predict this. The instability only appears at 500K scale
  (wider molecule mix, CPU-eigh route for N>32, many more steps at peak lr).
* d_+ (K layer) degraded as well, so the shared cause is upstream of the refiner. Candidates not separated by this experiment: eigenvector-adjoint gradients through near-degenerate
  spectra in the K_+ layer (the encoder and K layer were identical to Round 1), or the high-lr phase of the unchanged lr 1e-3 / 2-pass warm-up schedule interacting with the longer, deeper unrolled refiner.
  I did not run diagnostics to split them (no Round 3, and the instruction forbids further runs).

## Conclusions

1. The single-mechanism hypothesis (refiner depth + bound fixes X-layer precision and stability) is falsified at 500K: the change made training diverge. Bounding the radial coefficient did not control gradients.
2. The best evidence for the architecture remains Round 1: automorphic stratum better than old Gate 2A (M2 131.0 vs 144.0 meV, 4-permutation spread p90/p99 down about 4x/3x), overlap and clash essentially gone,
   latency 0.055 ms/mol, but raw SPD1/3/4/5+ and RMSD miss the gates by 3-8%, non-automorphic short range is about 2x worse than old Gate 2A, and M1 (112.8 meV) is better than v2 (119.9 meV) as an M2 front end.
3. Recommended next decision (for the coordinator, not executed): do not spend more on the 8-step/bounded variant. If v2 is continued, first run a cheap 500K-scale optimizer-stability diagnostic
   (per-component gradient norms of K layer vs refiner on the first 300 steps; lower peak lr and longer warm-up as a separate, single change) before any new 50-pass run.
