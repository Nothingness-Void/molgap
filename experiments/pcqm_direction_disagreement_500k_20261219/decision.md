# Decision: direction disagreement for near/far peak mass (P0)

Verdict: STOP_BRIER_NOT_BETTER. The direction signal adds nothing. The dev rows were not scored (gate rule). Branch only, no push.

## What was tested
For atom pairs 3 to 6 bonds apart, the front gives a 64-bin distance distribution. The old head first averages the two ordered pair vectors
(i to j, j to i). We ran the same head on each vector, took the per-bin absolute difference of the two probabilities, and fed its window
sums to a calibrator that decides how to split mass between the near peak and the far peak. The control calibrator is identical but gets three
redundant transforms of the old probabilities instead. Both are gradient-boosted trees on the same pairs, weights and settings
(300 rounds max, early stop). Targets: DFT distance falls in the near window / far window / elsewhere. Cross-fit: front A (rows 0-250K) is scored
on rows 250K-500K, front B on rows 0-250K; 40% of scaffold groups form the test part; graphs seen in the front's own training half are dropped.

## Numbers (3-class Brier, molecule-equal, test part; lower is better)
| | half A (front trained on 0-250K) | half B (front trained on 250K-500K) |
|---|---|---|
| test molecules / eligible pairs | 88,059 / 4.43M | 88,513 / 4.56M |
| original probabilities | 0.3025 | 0.3378 |
| control calibration | 0.2807 (-0.0218 vs original, CI -0.0225 to -0.0211) | 0.3163 (-0.0214, CI -0.0225 to -0.0205) |
| candidate (direction) minus control, 3-6 hops | -0.000003 [-0.000030, +0.000024] | +0.000108 [+0.000060, +0.000157] |
| 3-hop / 4-6-hop | +0.000056 [+0.000018, +0.000095] / -0.000047 [-0.000086, -0.000006] | +0.000154 / +0.000081 (both CI above 0) |
| strict unseen scaffold slice | 0.000000 [-0.000064, +0.000070] (21,347 mol) | +0.000183 [+0.000080, +0.000283] (34,263 mol) |
| pairs with minor window mass >= 0.10 | -0.000008 [-0.000125, +0.000105] | +0.000166 [+0.000052, +0.000280] |

Gate G1 needs candidate better than control with the CI upper end below zero in BOTH halves, and the same sign on the strict slice. Half A is
zero (CI spans zero; the small 4-6-hop gain of 0.00005 is 0.01% of the Brier and is offset by the 3-hop loss), half B is a small loss. G1 fails.
G0 (the two directions differ at all) passed, but see doubt 1. G2 (shuffle) is NOT evaluated: with no positive true gain it is vacuous (shuffled
features cost 0.0014 Brier in both halves, so the tree does read them, and they still add nothing over the control).
Eligible fraction: 99.96% of 3-hop and 99.8-99.9% of 4-6-hop pairs have two local peaks 3+ bins apart with complete windows (the ruling sets no
mass threshold); 23-27% (3-hop) and 40-45% (4-6-hop) have a minor window with at least 0.10 mass.

Deviation, disclosed: the FIRST screening run used the feature |window-mass(p_ij) - window-mass(p_ji)| (absolute value of the sum) instead of the
protocol's sum of per-bin absolute differences. An advisor review caught it; the extraction and screening were rerun with the protocol feature and
the above table is that rerun. The first run gave +0.000033 [+0.000005, +0.000060] (A) and +0.000040 [-0.000002, +0.000078] (B): same verdict
(files `*_windowsum*`).

## The part that does work: plain calibration
The control alone cuts Brier by about 7% (0.0214 to 0.0218 absolute) with CI far from zero in both halves, in every hop band (3-hop -0.011, 4-6-hop
-0.027 to -0.028) and on the strict unseen scaffold slice (-0.024 to -0.026). So the 3-class split of the near/far/outside mass is mis-set in the
original distributions, and context-aware calibration fixes part of it. Whether that moves gap MAE was NOT measured: the dev score is allowed only
if the direction gate passes. A separate pre-registered dev test of the control alone would be the next step if the lead wants it (the ruling's
"if only plain calibration helps, report that simplified result" cannot be executed under this protocol's stop rule).

## Post-hoc supplement (not a gate, labelled as such)
To check that the result is not an artefact of the head, we used the raw 32 channels (25% random subsample of eligible pairs, same cross-fit).
A calibrator that also sees the symmetric average vector beats the control by only 0.0010 Brier (about 0.3%; it hit the 300-round cap, so it may
gain a little more). Adding the 32 channel-wise absolute disagreements gives no gain over the average vector alone (+0.00027 and +0.00037, i.e. slightly
worse; early stopping differs between arms, so read this as "no gain"). The per-bin candidate on this subsample is again zero (+0.00002 and +0.00004,
CI spans zero). The two directional vectors carry no usable information for this task, in either form.

## Doubts
1. The head was trained only on the averaged vector, so on a single-direction vector it is out of its range: the total variation between the two
   directional distributions has median 0.52 and 90th percentile 0.92. The |p_ij - p_ji| feature is therefore a measure of head
   misbehaviour as much as of direction. The 32-channel supplement avoids the head and agrees.
2. The calibrators are trained on 250K-row fronts; the final target is the 500K front (never reached, since the gate failed). Not tested.
3. Eligibility has no mass threshold, so most "two-peak" pairs are one real peak plus a noise bump; they dilute the Brier mean. The contested slice (minor window >= 0.10)
   gives the same sign.
4. Front B's training range is confirmed by its log (250,000 graphs per pass, identity rows 500000) and by cross-entropy (own half 0.665, other half 1.19;
   front A 0.733 and 1.079); `fold_meta.json` was written after training.
5. One run per front, same seed; no repeat of the tree fit.

## Files
protocol.md (+ Amendment 1), result.json, screen_result.json, screen_vec_result.json, evidence/extract_meta*.json; code: groups.py, extract.py, common.py,
calib.py, screen.py, screen_vec.py, final_score.py (not run). Jobs: dd-groups 1219-175529, dd-extract-full 1219-180616, dd-screen 1219-180859,
dd-extract-full2 1219-183526 and dd-screen2 1219-183812 (rerun with the protocol feature), dd-extract-vec2 1219-183534, dd-screen-vec2 1219-184639 (first runs: 1219-180616, -180859, -181551, -182655; 1219-181814 was cancelled while waiting for RAM).

# Micro-test (Amendment 2, commit 7383d5c39): does plain control calibration lower dev gap MAE?

The direction verdict above is unchanged (closed). This is the ruling's fallback: the control calibrator alone, no direction feature.
Verdict (frozen rule): **NULL**. Job 1219-185511 (calibrator fit 1219-185424). Dev rows [501000,550000), 49,000 molecules, scored once.

| arm | gap MAE (meV) | minus original, paired, 95% block CI |
|---|---|---|
| original (frozen M1 + frozen C1, K=1) | 92.005 (anchor 92.005 reproduced) | - |
| control calibrated, all eligible pairs (PRIMARY) | 91.720 | -0.286 [-0.787, +0.282] |
| control, only pairs with minor window >= 0.10 (secondary) | 91.732 | -0.273 [-0.507, -0.000] |

The primary arm gains 0.29 meV, far under the 1.0 meV bar, and the CI spans zero. The secondary arm's CI only just clears zero (upper end -0.0004);
it is a second look at the same data and would still be BELOW_BAR by size, so it does not change the verdict.
Calibrator: one control model, fit on 25.45M out-of-fold pairs of 497,035 molecules (rows 0-499,999 only; front A scored rows 250K-500K, front B rows
0-250K; unparsable and same-graph pairs dropped). No dev, no tail rows. It moved the near-window mass by 0.048 per eligible pair on average
(2.70M eligible pairs; 48,996 of 49,000 molecules have one).

By rotatable-bond band (primary arm minus original; meV):

| bonds | molecules | original MAE | change [95% CI] |
|---|---|---|---|
| 0 | 1938 | 74.98 | +0.01 [-0.50, +0.55] |
| 1-2 | 13100 | 74.73 | -0.65 [-1.05, -0.25] |
| 3-4 | 19904 | 93.08 | -0.28 [-0.73, +0.17] |
| 5-7 | 12858 | 107.11 | +0.09 [-0.92, +1.29] |
| >=8 | 1200 | 128.35 | -0.90 [-3.41, +3.03] |

Only the 1-2 bond band clears zero (-0.65 [-1.05, -0.25]); with five bands this is a weak, unplanned look. The 5-7 and >=8 bands (largest errors) do not gain.

Reading and caveat: the control cut peak-split Brier by 7% on held-out front outputs (screening above) but that gives only a 0.3 meV gap gain.
The back C1 was trained on in-sample (sharper) M1 outputs, while the calibrator was fit on out-of-sample outputs of 250K-row fronts, so the
calibrated split may not suit M1 or C1. The test measures exactly this deployed combination. It does not rule out calibration fit on M1's own
held-out outputs or a back trained with calibrated inputs; neither was tried. Recommendation: close this simplified route at its current form.

## Registration
Registered after the run on 2026-12-19; protocol.md froze the rules before any result (protocol b0affe955; Amendment 1 c23a2a9bf; Amendment 2 7383d5c39, committed before the
control-only dev scoring). The RML record mode is `prospective` only because the schema accepts nothing else; no RML plan existed before the run. Outcome
`NEGATIVE_UNDER_CONTRACT`: the direction candidate failed gate G1 (STOP_BRIER_NOT_BETTER). `failure_mode` is `below_gate` because the only Gap effect measured, the control-only dev
micro-test (92.005 to 91.720 meV, NULL), moves in the favourable direction but far under the 1.0 meV bar; the direction route itself had no Gap effect measured
(its dev scoring was never run). `effect_meV` and `ci_meV` hold that control-only dev difference (-0.286 [-0.787, +0.282]), not an effect of the direction feature.
The header line above ("The dev rows were not scored") refers to the direction arm; the dev rows [501000, 550000) were read once, only at the Amendment-2 scoring.
Role use: development consumed (rows [501000, 550000), once); training-range rows [0, 500000) read for the front pair distributions, DFT distance labels and calibrator fits
(no Gap label read from them); tail holdout v1, official validation and test untouched. Cost: local RTX 5060 and CPU, measured wall 0.530 h summed over all `dd-*`
scheduler jobs that started (3 failed smokes included), of which 0.196 h on GPU jobs; cpu and queue hours missing.
