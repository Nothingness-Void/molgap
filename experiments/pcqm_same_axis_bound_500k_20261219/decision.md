# Decision: same-axis near/far coupling bound for the frozen C1 back

Verdict (frozen rule, protocol.md): **STOP_BOUND_BELOW_1MEV**. The single-group four-scenario version stops. Nothing learned was built.

What was measured: for the C1 back with the frozen 500K M1 front, one group of two atom pairs crossing the same non-ring rotatable bond per molecule; four back runs with the
near/far conditional expected distance features; I = g11 - g10 - g01 + g00; per-molecule bound |I| * max(pq - L, U - pq). It is an **upper bound for these fixed scenarios, not a predicted
Gap gain**. No Gap label was read for it. No tail-holdout, official valid or test row was touched. Inference only.

Harness check passed: C1 prediction on dev 500000..549999 differs from the oracle-bands stored prediction by at most 4.3e-6 eV; MAE from that file's stored truth = 91.6757 meV.

## Numbers (all-molecule mean bound in meV, uncovered molecules count 0; 95% CI over blocks of 1000 rows)
| set (rows) | same-axis (verdict) | wrong-axis control | strict variant | same_sym variant | shuffle (p,q within band) |
|---|---|---|---|---|---|
| TRAIN_A [400000,420000) | **0.106** [0.088, 0.125] | 0.106 [0.090, 0.123] | 0.038 | 0.306 [0.278, 0.337] | 0.094 |
| TRAIN_B [460000,480000) | **0.139** [0.122, 0.155] | 0.129 [0.108, 0.153] | 0.060 | 0.339 [0.314, 0.366] | 0.120 |
| DEV [501000,550000) | 0.200 [0.141, 0.283] | 0.246 [0.206, 0.290] | 0.037 | 0.393 [0.299, 0.514] | 0.176 |

Both training parts are below 1.0 meV by a factor of 7 to 9. The upper end of every interval is below 0.6 meV in every variant and set.

Coverage (molecules with a valid group; same-axis primary): TRAIN_A 26.9%, TRAIN_B 33.8%, DEV 34.0%. Rotatable bonds 3-7: 32.5%, 36.3%, 32.0%.
By band (0 / 1-2 / 3-4 / 5-7 / >=8), TRAIN_A: 0% / 29.5% / 32.8% / 31.7% / 14.0%; TRAIN_B: 0% / 40.1% / 37.0% / 34.7% / 16.8%; DEV: 0% / 46.1% / 35.7% / 26.5% / 10.7%.
Where molecules drop out (TRAIN_A, out of 20,000): no pair across a rotatable bond 2,552; no group with two two-peak pairs 6,096; skipped by the frozen exact-tie rule 5,977; covered 5,374.
The tie rule alone removes about 30% of the molecules (equivalent atoms such as the two ortho carbons of an aryl ring give identical groups); the `same_sym` variant keeps them and roughly doubles
coverage (57-60% train, 58.5% dev), which triples the bound to about 0.3-0.4 meV. Still far below 1.0.

Bound by rotatable band, all molecules in band (TRAIN_A / TRAIN_B / DEV, meV): 1-2: 0.07 / 0.11 / 0.11; 3-4: 0.15 / 0.17 / 0.21; 5-7: 0.22 / 0.25 / 0.29; >=8: 0.16 / 0.21 / 0.31.
Rotatable 3-7 only: 0.171 / 0.191 / 0.241.

Distributions on covered molecules (TRAIN_A same-axis): |I| median 0.84 meV, 75th pct 3.1, 95th pct 14.8, max 131; p and q median about 0.48, but p and q below 0.05 for a quarter of them
(near/far events that are almost certain give width near 0); width max(pq-L, U-pq) median 0.05, 95th pct 0.24, hard maximum 0.25; per-molecule bound median 0.02 meV, 95th pct 1.9, max 32.
The mean bound is carried by the tail: the top 10% of covered molecules hold 72-76% of it. Mean |I| over covered molecules: 3.5 / 3.6 / 4.4 meV (TRAIN_A / TRAIN_B / DEV);
mean signed I: 0.18 / 0.58 / 1.67 meV. Mean signed bound: 0.009 / 0.000 / 0.044 meV (signed bound is about zero: no systematic direction).

## Reading
1. The stop is structural. Width <= 0.25 for any p, q. Even with 100% coverage and the observed mean |I| of 3.5-4.4 meV the all-molecule bound could not exceed 0.9-1.1 meV, and
   only if every group sat at p = q = 0.5. At the observed coverage and p, q spread the bound is 0.1-0.4 meV, so no choice of coupling law on these groups can move the C1 Gap by 1 meV on average.
2. The bound is not specific to the same axis. A pair of pairs on DIFFERENT bridges gives the same bound (0.106 vs 0.106, 0.129 vs 0.139, 0.246 vs 0.200 on dev). So even the small |I| seen is mostly the back's generic nonlinearity in two
   distance features, not a hinge effect. The shuffle control (p, q permuted within band, own I kept) gives 0.094 / 0.120 / 0.176, so entropy-selected groups align with large |I| only slightly (about 10-15%).
3. The stricter group definition (no other rotatable bond on a 3-hop path) lowers the bound further (0.04-0.06).

## Doubts (stated, not fixed)
- Training-internal rows are in-sample for M1 and C1, so their probabilities may be sharper than held-out; dev (held-out) is not lower, it is higher (0.20 vs 0.11-0.14), but still 5x below the line.
- The fixed scenarios replace the near/far E[RBF] features and keep the original entropy and std (as specified). C1 never saw such conditional inputs; a different scenario construction or a back retrained for them is outside this bound.
- The bound covers the coupling of ONE group per molecule. Several axes per molecule, 4-6 hop-only or learned back readouts are not bounded here. Not computed: strict unseen-scaffold slice (training rows are seen by construction).
- The mean of the independent-weight prediction minus C1_P on covered molecules: +0.08 meV (TRAIN_A), -0.15 meV (TRAIN_B), -0.94 meV (dev); the conditional-mean scenarios do not reproduce the original prediction exactly, but they are far from 3-4 meV.
- One molecule per set fails the RDKit order check and is uncovered (counted).

## Next step this supports
Do not build the learned dependence for the single-group four-scenario version. The shared lever (near/far probability assignment on single pairs) is the council's first item; this result says nothing against it.

## Registration
Registered after the run on 2026-12-19; protocol.md froze the rule before any bound number (commit 3c6bdbd09; addendum 1, commit 06ba7f375, also before any bound number).
The RML record mode is `prospective` only because the schema accepts nothing else; no RML plan existed before the run. The record is the inference-only diagnostic
outcome `NO_TRAIN` (no training, no promotion, no budget decision); `effect_meV` is null because the bound is not an effect; failure mode `below_gate`
(bound below the frozen 1.0 meV line). Role use: no Gap label read for the bound (labels and coordinates zeroed on training rows); development consumed only through the
harness check against the stored oracle-bands predictions (rows [500000, 550000)); tail holdout v1, official validation and test untouched. Cost: local RTX 5060 inference,
full run about 6.5 min wall (job 1219-180110-sab-full), other measures missing.
