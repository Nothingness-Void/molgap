# Decision: interpolated-distance training at 500K, seed 42 (NULL, s43 not run)

Verdict by the frozen rule (`protocol.md`, committed 319ff36e6 before any training): **NULL**. The early-stop rule applies: delta(42) = -0.403 meV is above -1.0, so s43 was not run. This is INSUFFICIENT for PASS and closes the line at 500K. Branch only, no push.

## Question
Does a C1 back trained on mixed inputs x = (1-q)*x_pred + q*x_true (q = 0 with p 0.8, 1 with p 0.1, U[0.4, 0.6] with p 0.1) score lower on pure-2D dev than its matched control? The inference diagnostic had shown a response at q = 0.25 (0.42 of the full oracle gain).

## Result (`result.json`, dev rows [501000, 550000), 49,000 molecules, C1 K=1, final EMA, row-level paired bootstrap 10,000 resamples, seed 0)
| | arm | control | delta (meV) | 95% CI |
|---|---|---|---|---|
| seed 42 | 91.087 | 91.490 (short35, local) | -0.403 | [-0.594, -0.224] |

K=8 (report only): arm 90.805, control 91.247. Per molecule diameter band (report only, delta meV): <=3 hops -2.25 (n 81), 4-6 hops -0.55 (n 7,067), 7-9 hops -0.31 (n 31,251), >=10 hops -0.56 (n 10,601). Training logs showed the drawn q as planned (mean 0.150, q = 1 in 10.0%, mid range in 10.0% of molecules). The arm used the same two weight files and the same source files as the control (M1 hash c5b2b06d, M2 hash 460698c2, source hash 9ba9bb23). Wall 296 s per pass, 1.70 h for the run; peak VRAM 2.2 GB (card 3.8 GB).

## Reading
The gain is real but small: the interval excludes 0, yet -0.40 meV is far under the -3.0 meV gate and under the -1.0 meV bar that would have allowed s43. The back already gets most of the robustness from the noisy M2 pretraining; the single-model 500K line is on a plateau. The mixed-input idea is not a lever at this size. It is not recommended to run s43 or a longer or higher-q variant at 500K.

## Limits
- One seed only (s43 was not run by rule). The delta carries run-to-run noise (sd about 0.19 meV for one chain) and no second chain.
- The control was one run; the C1 differs from it in the training input only, but GPU kernels are not deterministic.
- The denoise loss was left unchanged; with q > 0 its target is partly readable from the input. A variant that masks it was not tried.
- The gate rows were also read for per-pass monitoring (all 50,000 dev rows, q = 0); no stop or snapshot was chosen from them.
- Tail holdout, official validation and test were not read.

## Registration
Prospective record `T-pcqm-interp-train-500k-20261221` was frozen before training (policy `pcqm-interp-train-500k-20261221`, commit ce7421e9b). Outcome `NEGATIVE_UNDER_CONTRACT`, failure mode `below_gate` (the schema has no NULL; the delta is in the favourable direction but under the bar). Cost: local RTX 5060, 1.713 h wall over scheduler jobs `1221-011819-interp-train-smoke` and `1221-012057-interp-train-s42` (GPU jobs); the CPU scoring run was not queued and is not counted.
