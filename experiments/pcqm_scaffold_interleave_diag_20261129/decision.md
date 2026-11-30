# Decision: acyclic-scaffold interleave collision count (2026-11-29)

Facts only. Protocol and kill rule: [protocol.md](protocol.md), committed before any count
(commit fa79d775b). Script: [interleave_diag.py](interleave_diag.py). Numbers:
[results/summary.json](results/summary.json). Local CPU, no training, no label read;
tail, official valid, test and the 50K dev rows were not parsed (SMILES of idx 0..499999 only).

**Outcome: NO_TRAIN. Rule K1 fired: pooled R at batch 128 on the primary key is 1.067, below 1.25. Rule K2 did not fire: the kept and dropped sets are identical.**

## Prior-work check (details in protocol.md)
The +5.13 meV (`k1_oversample`) and +5.84 meV (`k1_lds`) figures are in
`experiments/pcqm_direction_screen_100k_20261114/decision.md`. They are K1 at 100K, one
seed each, vs an in-round baseline of 141.02 meV, row-bootstrap CI only. Oversample
changes the sample set (weight 2 for radical or no aromatic ring); lds reweights the loss.
Neither changes batch order. No record tested within-pass scaffold order for accuracy.

## Real 500K setting
76 of 76 recipes with a 500,000-row train block: batch 128, `torch-pass-randperm`,
`drop_last=true`. Batch 1024 only in the GPT-T b1024 runs. No batch-256 500K recipe
was found. The repo `PassBatchSampler` reproduced the explicit `randperm(500000,
seed+pass)` order exactly for all 3 batch sizes x 9 permutations (seeds 42,43,44 x
passes 0,1,2); torch 2.7.1 (same as IMS). `drop_last` drops 32 rows (batch 128, 256) or
288 rows (batch 1024) per pass, a different random set each pass, so zero dropped
samples is not true of the current sampler.

## Keys
500,000 rows: 9 unparsable SMILES (no key), 29,928 acyclic, 470,063 with rings.
Primary key P (acyclic skeleton): 4,792 distinct keys; 293 groups with >= 20 members
cover 15,791 rows (largest group 215). Exploratory X1 (all acyclics one class): 29,928
rows. Exploratory X2 (generic Murcko, ring molecules): 857 groups with >= 20 members cover
436,078 rows (largest 126,373).

## Collisions vs the random-shuffle null (pooled over 9 permutations per cell)
R = observed same-batch same-key pairs / analytic null. E = share of keyed kept rows
sharing a batch with a same-key row. F = pigeonhole floor of an ideal interleave.

| key | B | null pairs / pass | R pooled (min-max, SD) | E keyed | F | pairs after interleave |
|---|---:|---:|---|---:|---:|---:|
| P, g>=20 | 128 | 162.8 | 1.067 (0.897-1.130, 0.078) | 2.17% | 0 | 0 |
| P, g>=20 | 1024 | 1311.0 | 1.000 (0.990-1.013, 0.011) | 14.9% | 0 | 0 |
| P, g>=20 | 256 | 327.0 | 1.044 (1.015-1.122, 0.034) | 4.17% | 0 | 0 |
| P, g>=2 | 128 | 173.7 | 1.074 | 1.33% | 0 | 0 |
| P, g>=200 (1 group, 215 rows) | 128 | 5.8 | 0.856 (0.513-1.027, 0.210) | 4.65% | 0 | 0 |
| X1 all acyclic | 128 | 113,741 | 0.999 | 99.96% | 100,120 | 100,120 |
| X2 Murcko, g>=20 | 128 | 2,515,654 | 1.000 | 71.6% | 2,374,454 | 2,374,454 |

At batch 128 the primary key puts a same-key pair in a batch for 0.069% of all kept rows
(2.17% of the 15,791 keyed rows). The sampler is a uniform permutation, so observed pairs
match the null to within sampling noise in every cell (R = 1.000 where pair counts are
large). For X1 and X2 the interleave removes 12% and 6% of the pairs; the rest is forced by
group size (pigeonhole).

## Sample-set checks (asserted per permutation, all 15 key-by-batch cells x 9 permutations = 135 checks passed)
- Interleaved order is a permutation of the baseline kept rows (same multiset, nb*B rows).
- The dropped set equals the baseline dropped set.
- Achieved pairs >= floor.

## What this does and does not show
The count shows the collision rate equals the random null, as the sampler design implies.
It sizes the possible effect (primary key: about 0.07% of rows touched at batch 128). It
does not measure accuracy and does not show that interleaving would or would not help.
R at B=128 for the primary key rests on about 163 expected pairs per pass; per-permutation
R ranges 0.90-1.13 (pooled SE about 0.026). One seed set, local torch only.

No training screen is released. Reopening needs a new frozen question and user authority.
