# Decision: A0, does the place of a conformer change matter? (rows [0,500000), CPU)

Verdict by the frozen rule in protocol.md: **STOP_NOT_ABOVE_ZERO**. The combined model (3-hop plus 4-6-hop environment) did not beat
"predict no change" or the hop-only model. Numbers: `result.json`. Code: `canon.py`, `groups.py`, `fit.py`. Post-hoc probe: `posthoc.py`.
Only training rows [0,500000) were read. Dev rows, tail rows, official validation and test were not opened. No model scores, no GPU.

## What was asked
Given how big a geometry change is and how far apart the atoms are in the graph, does knowing the chemical place of the change cut the
error of the signed Gap difference between two conformers of the same molecule, across scaffolds?

## Groups (my definitions, rows [0,500000))
- Same raw SMILES string, 2 or more rows: 6,432 groups. This is the report's number; 5,664 of them have different Gap labels.
- Same stereo-kept RDKit graph: 6,452 groups, 13,343 rows, 5,683 with different labels. (The audit's 7,581 groups / 2,020 dev rows counted rows [0,550000).)
- Kept for the test (same raw string, valid DFT geometry, atom order checked, labels differ): **5,659 groups**, 11,713 members, 6,610 member pairs,
  **1,880 independent scaffolds** (258 groups are acyclic and use their 2D skeleton). 5,328 groups have 2 members, 331 have more.
  Lost on the way: 768 groups with equal labels, 20 with mixed raw strings, 5 with bad geometry. Both size thresholds (200 groups, 50 scaffolds) are met.
- Groups where the shuffle can change something: 5,647 (1,875 scaffolds).

## Numbers (signed dGap MAE in meV, 5 scaffold folds, 95% interval from a scaffold-block bootstrap)
| readout | MAE | interval |
|---|---:|---|
| 1 zero change | 137.13 | 127.0 to 149.8 |
| 2 seven hop classes | 134.28 | 124.8 to 145.3 |
| 3 hop count only | 136.28 | 126.6 to 148.0 |
| 4 plus 3-hop environment | 135.37 | 125.6 to 147.0 |
| 5 plus 3-hop and 4-6-hop environment (candidate) | 137.24 | 127.0 to 150.0 |
| 6 same as 5, positions shuffled (mean of 5 draws) | 137.79 | 127.7 to 149.9 |
| strongest conventional baseline (picked on train folds: 3-hop env, 3-hop env, 7 classes, 3-hop env, 7 classes) | 134.80 | 125.3 to 145.9 |

Paired differences, candidate minus other (negative is better):
- candidate minus zero: +0.11 [-1.24, +2.64]. Candidate minus hop-only: +0.95 [-0.65, +3.86]. Both upper bounds are above zero, so the stop rule fires.
- candidate minus strongest baseline: +2.43 [+0.27, +5.84]; relative change -1.8% (the bar was +10% better).
- candidate minus shuffled, 5,647 permutable groups: -0.56 [-1.53, +1.23]. Shuffling did not clearly hurt.
- The ridge fits shrank to near zero for the candidate (penalty at its largest value in 2 of 5 folds). The 7-class model alone was 2.9 meV (2%) under zero.
- Size matters for how big the label gap is, not for its sign: zero-change MAE is 55, 140, 216 meV in the three terciles of mean 3-hop change (0.03, 0.14, 0.29 A); no readout recovered the sign.

## Post-hoc probe (not part of the verdict; seen after the frozen result)
A small tree model (fixed settings, 150 rounds, L1 loss, made antisymmetric by flipping signs) on the same features, same folds:
7 classes only 134.35 (-2.78 vs zero [-4.76, -1.11]); plus 3-hop environment 130.62 (-6.51 [-8.59, -4.81]); plus 4-6-hop environment only 133.50;
plus both 130.70 (-6.43 [-8.38, -4.89]). Shuffled positions (5 draws): both-environment 133.84, so true minus shuffled -3.13 [-3.90, -2.09];
3-hop only -3.17 [-3.92, -2.17]; 4-6-hop only -0.51 [-1.00, -0.16]. Against the tree model on 7 classes the best case is -3.7 meV (2.7%).
Reading: with a nonlinear model the place of a 3-hop change carries signal (shuffling removes most of it), and the 4-6-hop environment adds almost nothing.
The size is small: 4.7% below zero, 2.7% below the best class-only tree, far under the 10% bar. The tree probe was run on the same rows after the frozen verdict, so it is a lead, not a test.

## Limits
- Signed differences do not fix the absolute Gap: add one constant to all conformer labels of a graph and every dGap stays the same. A pass would only show that the
  sensitivity transfers across scaffolds, not where the absolute Gap sits.
- Groups were chosen because their labels differ (task rule). Labels come from one DFT conformer per row, so label noise is large (zero-change MAE 137 meV).
- The frozen family is linear (sums of distance and squared distance per environment cell). A null here is a null for this family only; the tree probe shows the family was too weak to see a 3-hop position effect.
- Atom classes are coarse (8), the position merge uses topological symmetry ranks, and members of one group share the raw string (21 members with other strings were dropped).
- One run, no second seed; the shuffle used 5 draws. Dev rows were kept unread, so no model score exists to compare.

## What follows
No 2D transfer test (enriched 100K arms) is justified by the frozen rule. A separately frozen follow-up could test the tree-type readout on 3-hop environments only,
with a fresh data source (rows outside [0,500000) are reserved), and would need its own gate.

## Registration
The RML plan (prospective, with policy `pcqm-conformer-response-a0-20261220`) was committed before any group or model was built (protocol 7315081e5, scripts 54dbc3121,
plan dbc4316c8). Outcome `NEGATIVE_UNDER_CONTRACT`: the candidate failed gate 2 (STOP_NOT_ABOVE_ZERO). `failure_mode` is `discriminator_missing`: the frozen linear family could not
discriminate, and the tree probe suggests a signal that this gate did not test. `effect_meV` is null (no Gap model effect measured on a protected role). Role use: Gap labels of training rows
[0,500000) read and scored in cross-validation; development block, tail holdout v1, official validation and test untouched. Cost: CPU only, measured wall about 0.15 h.
