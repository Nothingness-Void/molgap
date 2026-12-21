# Decision: interpolated-distance diagnostic (500K, inference only)

Outcome: PROCEED_TO_TRAINING_ARMS. This only allows preparing interpolation training arms; it is not an improvement claim.
Numbers: `result.json`; code `qsweep.py` + `score.py`; rule frozen in `protocol.md` (commit 819fdc6a6) before any run. Dev rows [501000, 550000)
only (49,000); the tail holdout, official valid and test were not read.

## Gate G0 (passed)
q=0 gives 92.00516 meV (recorded oracle value 92.00516, difference 5e-7); q=1 gives 64.76722 (recorded 64.76722, difference -6e-7).
On all 50,000 rows q=0 gives 91.676 (reference 91.676). The harness reproduces the oracle experiment.

## What was mixed
The 66-number row C1 reads for each pair (expected RBF of the front's probabilities, entropy, std): x = (1-q)*x_pred + q*x_true, with
x_true = [RBF(true DFT distance), entropy 0, std 0], the same substitution as the oracle's `C1_T_all`. Feature level, all pairs, K=1.
Note that C1 never saw entropy 0 / std 0 rows, so the q=1 end (and, a little, the rest) is off-distribution for it.

## Result (MAE meV, 49,000 rows)
| q | 0 | 0.25 | 0.5 | 1 |
|---|---:|---:|---:|---:|
| C1, mixed input | 92.005 | 80.524 | 68.325 | 64.767 |
| gain over q=0 | 0 | D25 = 11.48 [11.17, 11.81] | D50 = 23.68 [23.04, 24.34] | D1 = 27.24 [26.38, 28.12] |
| share of D1 | 0 | 0.422 [0.412, 0.431] | 0.869 [0.857, 0.882] | 1 |
Intervals: row-level paired bootstrap, 10,000 resamples, seed 0. D25 is 42% of D1 (rule: kill below 15%), so the outcome is PROCEED.
Shape: concave (early gain); nearly all of the gain is in hand by q = 0.5. Moving from q = 0.5 to 1 buys only 3.6 meV.

## Per hop band (feature mix on that band only, recovery over q=0, meV)
| band | q=0.25 | q=0.5 | q=1 (equals the oracle's T_h*) |
|---|---:|---:|---:|
| 1-2 hops | 0.29 | 0.56 | 0.99 |
| 3 hops | 4.49 | 9.33 | 16.07 |
| 4-6 hops | 5.81 | 12.45 | 18.58 |
| >6 hops | 0.43 | 0.80 | 0.77 |
The q=1 column matches the oracle-bands numbers (0.99, 16.07, 18.58, 0.77) to two decimals. The 3-hop and 4-6-hop bands carry the gain
at every q. The four band gains add up almost exactly to the all-pairs gain at q=0.25 (11.0 vs 11.5) and q=0.5 (23.1 vs 23.7), but overshoot at
q=1 (36.4 vs 27.2): the gains overlap at full truth, which is what flattens the all-pairs curve near q=1.

## Secondary (distance-level mix; not decisive)
Mixing the distance and then taking its RBF: D_0 (RBF of the expected distance, predicted uncertainty) is already 14.85 meV worse than the normal
input (106.86 vs 92.01), so C1 does not read it like the expected RBF. Against D_0, mixing gives 9.67 meV at q=0.25 and 24.95 at q=0.5.
This is a different object and does not change the decision.

## Doubts
- Mixing feature rows is not mixing distances; the rows at 0 < q < 1 are not the output of any front. A trained back may respond differently.
- C1 is frozen and off-distribution on the true-distance end, so a large response here shows that the back reads a better distance signal, not that
  a front can supply one. The decision only keeps the training arms open.
- The gain is carried by 3-hop and 4-6-hop pairs. A front would have to improve those pairs, mostly for flexible molecules (oracle-bands result).

## Run notes
Device: CPU, 8 threads, fp32 (free VRAM was about 2.0 GB when the run was planned, under the 2.5 GB rule; a game left free RAM at 2-4 GB). The RAM
floor (3 GB) tripped several times; the run resumed from `partial_50000.npz` (every 5 batches) over several scheduler jobs, so the final
predictions were produced across attempts (same code, same batch order); the last attempt's own timer reads 464 s. A late `partial.unlink`
raised PermissionError after the final file was saved (the partial file was still open); the result file is intact. A 512-row smoke run
(crash check) printed its MAE and I glanced at it; it is not scored and did not change the rule. Both frozen thresholds and arms are unchanged since
commit 819fdc6a6; later commits changed only the resume/RAM handling and the scorer's 50K reference field.
