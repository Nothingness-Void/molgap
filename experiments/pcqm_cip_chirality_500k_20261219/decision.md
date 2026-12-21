# Decision: CIP R/S instead of the CW/CCW chiral tag (500K, local, seed 42)

Verdict: NULL by the frozen rule. The change is not worse and may help a little, but the data do not show a gain. Closed at 500K. Branch only, no push.

## Question
The OGB atom feature column 1 is the RDKit chiral tag (CW or CCW). Which one a stereocentre gets depends on the order of atoms in the SMILES string,
not on the molecule. Does an order-independent label (CIP R/S) in its place lower the C1 dev error, and does it help most on chiral-marked molecules?

## What was done
Column 1 became the CIP slot (R or r to slot 1, S or s to slot 2, no label to 0) in the front M1 and in the C1 back. Same embedding table, same number of
parameters (5,883,745), same 35-pass front and 20-pass C1 recipe, seed 42, same M2 start. One local run on the RTX 5060 and one matched control
(`front-short35-20261215`). Rule frozen in `protocol.md` at 7a109c5e0 before any training. Dev rows [501000, 550000), 49,000 molecules; the last pass of each
stage was scored (final EMA, K=1); no snapshot picked.

## Result (frozen rule, `result.json`)
| set | rows | C1 MAE with CIP (meV) | control (meV) | paired delta (meV) [95% block CI] |
|---|---|---|---|---|
| all gate rows (decides) | 49,000 | 91.102 | 91.490 | -0.389 [-1.13, +0.288] |
| chiral-marked | 27,599 | 106.076 | 106.569 | -0.493 [-1.431, +0.343] |
| non-chiral (control subset) | 21,401 | 71.791 | 72.045 | -0.254 [-1.133, +0.503] |

Rule 1 (WORSE) fails: the CI lower end is below 0. Rule 2 (PROMOTE, delta <= -1.0 meV with CI below 0) fails: delta is -0.39 and the CI crosses 0.
Rule 3 (LIMITED, chiral CI upper end below 0) fails: the chiral CI upper end is +0.343. So NULL.

Front distance error (report only; mode-bin error in angstrom, heavy-atom pairs under 8 A, all gate rows), CIP front against control front:
1 hop 0.03856 vs 0.03855; 2 hops 0.03771 vs 0.03775; 3 hops 0.1391 vs 0.1399; 4-6 hops 0.3120 vs 0.3141; 7+ hops 0.7573 vs 0.7635; all pairs 0.2141 vs 0.2155.
Every band from 2 hops up is slightly better, most where the error is largest. The non-chiral molecules moved about half as much as the chiral ones (-0.25 against
-0.49 meV), although the CIP change leaves their inputs as they were; their weights still differ, so part of every delta is run-to-run noise.

## Order independence (shown before training)
The tag changes with the SMILES atom order in 49.6% of tagged atoms (2,000 random molecules, one random rewrite each; 594 of 959 chiral molecules have at
least one changed tag). The CIP label never changes: 2000 of 2000 molecules identical, 0 of 27,930 atoms differ. Through the OGB `smiles2graph` code, 200 chiral
molecules: raw tags differ in 124, the CIP swap in 0. So the input is now order-independent, but this gives no measurable gain at 500K.

## Caveats
- One seed, one control run. GPU kernels are not deterministic. The init spread of this chain is about 0.19 meV (sd, 50,000 dev rows), and the paired
  difference also carries run-to-run noise. A delta of -0.39 meV with a CI that crosses 0 is not evidence of benefit.
- M2 was pretrained with the tag in column 1, so C1 had to relearn the two chirality slots in 20 passes. The variant where the back keeps the tags (CIP in the
  front only) was not built. A CIP-pretrained M2 (about 50 more passes) was not run. This NULL does not close those two variants.
- 795 tagged atoms (123 molecules) get no CIP label and stay at slot 0; 10 rows do not sanitize in RDKit and get CIP 0. That is 0.2% of tagged atoms.
- The dev rows were also read for per-pass monitoring during training (dev CE of the front, dev K=1 MAE of C1). The protocol allowed no stop or snapshot choice
  from them and none was made. The gate rows have been used many times.
- Tail holdout, official validation and test were not read.

## Reading
Replacing the tag by CIP is a safe change that removes an order-dependent input, but at 500K it moves C1 by less than the noise. Chirality is not a lever
for the gap at this scale. Not recommended: another CIP run at 500K. Open only if someone freezes a new rule for a CIP-pretrained M2 or a back that keeps tags.

## Registration
Registered after the run on 2026-12-20. The prospective record `T-pcqm-cip-chirality-500k-20261219` was frozen before training (protocol 7a109c5e0); the rule in
`protocol.md` is the one applied. Outcome `NEGATIVE_UNDER_CONTRACT`: the schema has no NULL outcome, and the frozen rule found no gain at the gate, so it is the
closest valid outcome. `failure_mode` is `below_gate`: the paired delta (-0.389 meV, CI [-1.13, +0.288]) is in the favourable direction but far under the 1.0 meV
bar and the CI spans zero. `effect_meV` and `ci_meV` hold that delta. Role use: development consumed (rows [501000, 550000); read for per-pass monitoring and
for the scoring, never for selection); official train prefix [0, 500000) read for training; tail holdout v1, official validation and test untouched. Cost:
local RTX 5060, measured wall 3.290 h summed over all `cip-chirality-*` scheduler jobs (chain 3.219 h, smoke 0.054 h, scorer self-test 0.007 h, scoring 0.010 h);
all four were GPU jobs so device hours equal wall hours; cpu and queue hours missing. Jobs: 1219-191143-cip-chirality-smoke, 1219-191520-cip-chirality-score-self,
1219-191657-cip-chirality-s42, 1220-030158-cip-chirality-score.
