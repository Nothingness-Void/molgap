# Decision: bridge-forest structure diagnostic (2026-11-29)

Facts only. Setting: RDKit heavy-atom graphs of OGB train rows 0..499,999 and dev rows
500000..549999; E4 = equal-weight mean of four named experts on the 50,000 dev rows.
Protocol and kill rule: [protocol.md](protocol.md), committed before any full computation
(`9c9e816ca`). CPU only. No training, no tail, official valid or test row read.
Outputs: `results/analysis.json`, `results/invariance.json`, `results/posthoc.json`, logs.

## What ran
- Structure pass over 550,000 SMILES, 6 workers, 37 s (a first run, 44 s, had a
  `graph_diam` bug for multi-fragment molecules; fixed and rerun; the kill-rule inputs
  did not depend on it and were unchanged). Invariance 14 s. Analysis 6 s.
- Parse failures: 9 train rows, 1 dev row (excluded). Multi-fragment SMILES: 70 train, 0 dev.
- Our Tarjan bridges equal `not bond.IsInRing()` on every molecule (0 mismatches).

## Structure statistics (train 0..499,999 | dev 500000..549999)
| item | train | dev |
|---|---:|---:|
| bridges per molecule: mean / median / p90 / p99 / max | 6.24 / 6 / 10 / 14 / 17 | 6.75 / 7 / 10 / 13 / 16 |
| share with >= 1 bridge | 98.79% | 99.13% |
| ring-free (every bond a bridge) | 5.99% (29,926) | 2.33% (1,165) |
| ring-containing, no bridge | 1.21% | 0.87% (437) |
| ring-containing, >= 1 linker bridge (both sides hold a ring) | 25.97% | 40.68% (20,339) |
| ring-containing, pendant bridges only | 66.84% | 56.12% (28,058) |
| bridges as share of all bonds (all molecules / ring-containing) | 43.1% / 40.4% | 44.2% / 43.2% |
| bridge types: linker / pendant / acyclic (count) | 235,077 / 2,560,230 / 322,220 | 44,558 / 278,257 / 14,498 |
| forest components per molecule: mean / p99 / max | 2.21 / 5 / 8 | 2.24 / 5 / 7 |
| molecules with >= 2 forest components | 72.3% | 77.2% |
| share of atoms inside a nontrivial forest component | 60.7% | 61.5% |
| forest diameter (edges): mean / median / p90 / p99 / max | 3.48 / 3 / 6 / 10 / 17 | 3.71 / 3 / 6 / 9 / 14 |
| forest depth from canonical root: mean / median / p99 / max | 1.98 / 2 / 5 / 9 | 2.11 / 2 / 5 / 7 |
| share with forest diameter > 2 / > 4 / > 9 | 60.9% / 25.9% / 1.29% | 73.1% / 29.8% / 0.63% |
| share with forest diameter >= 7 | 8.86% | 7.62% |
| bridge-tree diameter (2-edge-connected-component hops): mean / p99 / max | 4.54 / 10 / 17 | 5.08 / 10 / 14 |
| full-graph diameter (atom hops): mean / p99 / max; share > 9 | 7.58 / 12 / 17; 13.3% | 8.19 / 12 / 15; 21.4% |

Forest components (train, 1,104,782 nontrivial components). Size in atoms: 2: 504,051; 3: 168,275;
4: 134,723; 5: 92,007; 6: 58,707; 7: 39,203; 8: 30,631; 9: 22,976; 10: 18,113; largest 18 (7 components).
Diameter in edges: 1: 504,051; 2: 270,683; 3: 117,483; 4: 82,681; 5: 51,173; 6: 34,411; 7: 19,794;
8: 12,119; 9: 5,921; >= 10: 6,466. Dev histograms are in `analysis.json`.

## Invariance (4,000 random rows of 0..499,999, seed 7; 3,957 have a forest; 11,871 permutation trials)
- Structural signature (bridge count, bridge rank pairs, component rank tuples, sorted
  (rank, depth)) under atom permutation: 0 mismatches.
- F1 (directed-edge messages excluding the reverse edge): max deviation from brute-force
  recursion 2.9e-16; vs a random non-canonical root 2.9e-16 (0 of 3,957 differ above 1e-9);
  under permutation 3.3e-16 (0 of 11,871).
- F2 (node states updated in place during the sweeps): under permutation with the
  canonical root 4.4e-16 (0 of 11,871 differ); vs a random non-canonical root, pooled output
  differs above 1e-9 in 3,551 of 3,957 molecules (max 1.66).
- Meaning: the schedule is root-invariant only in the directed-edge form; the in-place
  state form depends on root choice and needs the canonical root rule.

## Headroom, dev rows (E4 fusion MAE 93.33 meV; singles 97.43 / 97.93 / 101.86 / 100.01)
| subset | n | share | fusion MAE meV | ceiling share x MAE (meV) | rel. drop for 1 / 3 meV global |
|---|---:|---:|---:|---:|---|
| ring-free | 1,165 | 2.33% | 174.84 | 4.07 | 24.5% / 73.6% |
| >= 1 bridge | 49,562 | 99.12% | 93.25 | 92.43 | 1.08% / 3.25% |
| ring-containing, linker bridge | 20,339 | 40.68% | 86.09 | 35.02 | 2.86% / 8.57% |
| ring-containing, pendant only | 28,058 | 56.12% | 95.04 | 53.33 | 1.87% / 5.62% |
| forest diameter > 4 | 14,887 | 29.77% | 108.99 | 32.45 | 3.08% / 9.25% |
| forest diameter >= 7 | 3,810 | 7.62% | 129.47 | 9.87 | 10.1% / 30.4% |
| forest diameter > 9 | 316 | 0.63% | 174.23 | 1.10 | 90.8% / 272% |

Pasted numbers: 1,165 of 50,000 ring-free dev molecules: confirmed (2.33%). 50,000 / 1,165 =
42.92 meV subset drop for 1 meV global: confirmed. 4 x 42.92 = 171.67 meV: confirmed as the
required mean absolute change of one member of an equal-weight 4-fusion (a mean absolute
change; the signed mean is not the bound). Ring-free molecules have E4 MAE 174.84 meV; even
perfect predictions there would give at most 4.07 meV, and a 1 meV global gain needs a 24.5%
error cut on that subset.

## Deficiency (dev; E4 mean |error| by forest diameter, meV)
0: 102.7 (n=438); 1-2: 76.2 (12,996); 3-4: 92.6 (21,679); 5-6: 101.9 (11,077); 7-9: 125.4 (3,494);
>= 10: 174.2 (316). Stratified excess (n_atoms quartile strata, forest diameter >= 7 vs <= 4,
frozen) = 42.37 meV; per stratum 55.1 / 55.0 / 43.5 / 32.3; no stratum dropped; 7.62% of dev
rows have forest diameter >= 7.

## Frozen rule outcome
- Invariance: passes (no implementation defect).
- Reach path: R9 = 0.63% (needs >= 10%); r9 = 272%. **Fails.**
- Deficiency path: stratified excess 42.37 meV >= 10 meV and 7.62% >= 5%. **Passes.**
- Frozen verdict string: `WORTH_TRAINING_SCREEN` (through the deficiency path only).

## Post-hoc, non-frozen, non-promotional (`results/posthoc.json`)
The same stratified-excess statistic on other structural splits gives similar or larger
values, so the frozen deficiency path does not single out forest diameter:
n_bridge >= 9 vs <= 5: 35.1 meV; bridge-tree diameter >= 8 vs <= 4: 28.5; forest atoms >= 11
vs <= 6: 22.7; ring atoms <= 6 vs >= 12: 12.2; full-graph diameter >= 11 vs <= 8: -17.1;
ring-free vs rest: 84.0. Spearman of |error| with forest diameter 0.132, n_bridge 0.134,
bridge-tree diameter 0.105, full-graph diameter -0.025, n_atoms 0.017.

## Caveats
- Structure statistics cannot show that two-sweep helps; same-capacity same-time training is
  the only test of that. Dev rows chose the experts' checkpoints (E4 dev MAE optimistic).
- L = 9 for K1 assumes one hop per layer; global-attention experts have no hop limit.
- The nested-subgraph relative gain (2.031 / 132.5 = 1.5%, K1 100K, different recipe and scale)
  is context only; the required relative drop on all bridge-bearing dev molecules for 3 meV is
  3.25%, 2.1 times that.
- No follow-up is released by this diagnostic. Closed `NO_TRAIN`.
