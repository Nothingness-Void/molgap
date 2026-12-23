# Do M1 distances improve when forced into one 3D structure? (zero-training diagnostic, frozen before any number)

Question: M1 predicts each pair's distance distribution independently. Is the best 3D embedding of those distributions closer to the
DFT distances than M1's own per-pair point estimates?
Data: 2,000 dev molecules drawn with numpy seed 0 from the 500K dev cohort positions of source rows [501000,550000). Accepted 500K M1
(final EMA), CPU, fp32. No tail, official valid or test row. No training, no tuning after seeing a number.
Primary projection P1: 3D coordinates minimising sum w |d_ij(x) - median_ij| over all heavy pairs, w = 1/(std_ij + 0.1);
Adam lr 0.05, 600 steps, cosine to 0; 4 starts (classical MDS of the medians, and 3 with 0.3 A jitter), lowest objective kept.
P2 (report only): same starts, maximise the summed log-probability of the predicted distribution (linear between bin centres).
Metric: pair-averaged |error| on pairs with DFT distance < 8 A. Baseline: the BEST of M1 mean, median, mode on the same pairs.
Interval: bootstrap over molecules, 2,000 draws.
Check before reading: P1 applied to the true DFT distances must give MAE < 0.02 A, else INVALID.
Verdict: PASS if P1/baseline <= 0.95 and the upper end of the paired difference interval < 0; ABANDON if P1/baseline >= 1.0;
otherwise GREY. PASS only justifies designing a Gap test (the back must then be retrained on projected inputs); it is not a Gap result.
