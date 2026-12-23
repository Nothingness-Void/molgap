# Decision: triangle update in the 500K distance front (Kaggle dual T4, two inits)

Verdict: NEGATIVE by the frozen Gate B. Neither seed passes. Closed at 500K for this design (triangle update after every second block of the front,
hidden 32). Branch only, no push.

## What was tested
The front M1 (the model that predicts atom-pair distances) got a triangle update on its pair state after every second block (+70,080 parameters, +1.19%).
The back half (C1, 20 passes) is unchanged and reads the front's distances. Front 35 passes, then C1 20 passes, on 500K rows, in one Kaggle kernel with two
lanes: init seed 42 and init seed 43. Rule frozen in `protocol.md` at 6643b176c before any training. The question: does a better front lower the Gap error
of C1 (the decision, Gate B), and does the front get better on 3-hop and 4-6-hop pairs, where the oracle diagnostic put the recoverable loss (the mechanism
check, which never decides).

## Result: Gap error of C1 (dev rows [501000, 550000), 49,000 molecules, final EMA, K=1; `result.json`)
| seed | F_tri (meV) | matched 35-pass control (meV) | 60-pass control (meV) | bar to pass (meV) | paired delta vs matched control [95% block CI] | passes |
|---|---|---|---|---|---|---|
| 42 | 91.474 | 91.490 (`control35_s42`) | 92.005 | 88.490 | -0.016 [-1.062, +0.919] | no |
| 43 | 91.256 | 91.547 (`control35_s43`) | 92.005 | 88.547 | -0.292 [-1.287, +0.859] | no |

The bar is the control minus 3.0 meV; the matched bar is the stricter one (the 60-pass bar is 89.005). Both seeds miss it by about 2.8 to 3.0 meV. Against the
60-pass control the deltas are -0.531 [-1.406, +0.324] (seed 42) and -0.750 [-1.706, +0.159] (seed 43). Every interval crosses 0. On 50,000 rows the MAE is
91.193 and 90.965, not under the brief's 88.7. Mean over seeds of (F_tri minus matched control): -0.154 meV.

## Mechanism check (report only): the front did improve where predicted
Mode-bin distance error in angstrom, heavy-atom pairs under 8 A, gate rows. F_tri against the matched 35-pass control and against the 60-pass control.

| seed | 3 hops: F_tri / matched / 60-pass | 4-6 hops: F_tri / matched / 60-pass | all pairs: F_tri / matched |
|---|---|---|---|
| 42 | 0.13834 / 0.13991 / 0.14004 | 0.31144 / 0.31408 / 0.31437 | 0.21278 / 0.21553 |
| 43 | 0.13922 / 0.13987 / 0.14004 | 0.31357 / 0.31429 / 0.31437 | 0.21422 / 0.21536 |

The 3-hop and 4-6-hop error is below both controls in both seeds (`mechanism_explained` is true for both). The size is small: 3 hops -1.1% (seed 42) and
-0.5% (seed 43); 4-6 hops -0.8% and -0.2%, against the matched control. Seed 43 is worse than the 60-pass control at 7+ hops (0.7506 against 0.7479). On the
train rows [0, 50000) the F_tri front also fits tighter (seed 42, all pairs 0.1510 against 0.1632 for the matched control), so part of the gain is fit to rows
that C1 then trains on.

## What it means
The triangle update helps the distance front on 3-hop and 4-6-hop pairs, as predicted, but the gain is a fraction of a percent to about one percent of the
distance error, and it does not move Gap at 500K: C1 improves by 0.02 and 0.29 meV against a bar of 3.0, inside the noise. A better mode distance in the
front is not the lever for the Gap at this scale and with this back. No third or fourth init is called for, since neither seed is near the bar.

## Limits
- Two inits, and the two lanes share the batch order, the dropout stream and the accepted M2 start, so this is an init replicate and not a full replicate.
- The controls were reused, not retrained. `control35_s42` trained on the local RTX 5060 and F_tri on a Kaggle T4 (kernel nondeterminism and platform are mixed
  into the seed-42 difference; the polar-H record bounds that at about 0.4 meV). `control35_s43` trained on a T4 with its own M2 init 43, not the accepted M2.
- The triangle update sits after every second block only, with hidden width 32. Every-block placement, a wider hidden size and triplet attention are untested.
- The gate rows have been used many times. Per-pass dev monitoring appears in the training logs; no stop and no snapshot was chosen from it.
- Tail holdout v1, official validation and test were not read.

## Registration
Registered after the run on 2026-12-20. The prospective record `T-pcqm-front-triangle-500k-20261219` and policy `pcqm-front-triangle-500k-20261219.1` were frozen
before training. Outcome `NEGATIVE_UNDER_CONTRACT`, `failure_mode` `below_gate`. `effect_meV` is the mean over the two seeds of (F_tri dev MAE minus matched
control dev MAE) = -0.154 (seed-wise -0.016 and -0.292); `ci_meV` is the span of the two per-seed block intervals, [-1.287, +0.919]. Role use: development
consumed (rows [501000, 550000) read for the verdict and for per-pass monitoring, never for selection); official train prefix [0, 500000) read; tail holdout
v1, official validation and test untouched. Cost: Kaggle account `kaseichou`, 8.29 h wall on one dual T4 kernel (two lanes, both exit 0); local scoring job
`1220-171920-tri-score`.
