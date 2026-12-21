# Decision: Muon optimiser for the C1 back at 500K, seed 42 (NULL)

Verdict by the frozen rule (`protocol.md`, committed 2c2f832e4 before any training): **NULL**. delta(42) = -0.231 meV is above -1.0; one seed gives no PASS in any case. This was a low-expectation tuning arm (Opus estimate P(delta <= -3 meV) about 5%), run so the GPU did not sit idle overnight. Branch only, no push. No second seed was run.

## Question
Does the C1 back, fine-tuned with the K1 batched Muon optimiser on its 2D Linear weights (same lr 2.75e-4, decoupled wd 0.05, schedule, front, M2 init, seed), score lower on pure-2D dev than the matched AdamW control?

## Result (`result.json`, dev rows [501000, 550000), 49,000 molecules, C1 K=1, final EMA, row-level paired bootstrap 10,000 resamples, seed 0)
| | arm | control | delta (meV) | 95% CI |
|---|---|---|---|---|
| seed 42 | 91.260 | 91.490 (short35, local) | -0.231 | [-0.396, -0.062] |

K=8 (report only): arm 90.992, control 91.247. Per molecule diameter band (report only, delta meV): <=3 hops +0.17 (n 81), 4-6 hops -0.32 (n 7,067), 7-9 hops -0.26 (n 31,251), >=10 hops -0.09 (n 10,601). The arm used the same two weight files and the same source files as the control (M1 c5b2b06d, M2 460698c2, source 9ba9bb23; checked in the arm's `gate3_cloud.json`), so the control is reused. Wall 1.65 h for the run (about 290-307 s per pass), peak VRAM 2.2 GB (card 3.8 GB). The per-pass dev monitor (logged, never used to choose anything) fell from 94.0 to the final value without divergence.

## Reading
Muon is not a lever for the C1 back at this scale. The interval excludes 0 but -0.23 meV sits far under the -1.0 meV bar and the -3 meV gate; it is the same size as the interpolated-distance arm's -0.40 meV and close to the sd of one chain's init noise (about 0.19 meV). The K1 single-stage gains (-1.4 to -2.8 meV) did not carry over to a fine-tune from AdamW-pretrained weights, which is the plain reading; the data cannot separate that from a lr that is not matched to Muon here (no lr tuning was allowed).

## Limits
- One seed, one chain. Run-to-run noise sd about 0.19 meV; GPU kernels are not deterministic.
- Muon selection followed the K1 rule except the gap readout (`backbone.readout.*`, moved to AdamW after Opus review finding B1). `dist_in.mlp.*` (66->32, 32->32 distance featurizer) stayed in Muon by that rule; a stricter reading would give it to AdamW. Untested.
- No lr or momentum tuning (frozen). Control used fused AdamW, the arm foreach AdamW for non-Muon tensors (rounding only).
- Tail holdout, official validation and test were not read. The dev rows were also read by the per-pass monitor; no choice depends on it.

## Registration
Prospective record `T-pcqm-muon-c1-500k-20261221` was frozen before training (policy `pcqm-muon-c1-500k-20261221`, commit 347b22cfb). Outcome `NEGATIVE_UNDER_CONTRACT`, failure mode `below_gate`. Cost: local RTX 5060, 1.667 h wall over scheduler jobs `1221-033926-muon-c1-smoke` and `1221-034105-muon-c1-s42` (GPU jobs); the CPU scoring run was not queued.
