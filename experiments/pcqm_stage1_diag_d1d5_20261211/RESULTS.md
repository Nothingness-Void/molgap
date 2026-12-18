# D1-D5 zero-training diagnostics for A-KD (2026-12-11)

Local RTX 5060, FP32. Dev rows [500000, 550000) for scoring, [0, 500000) for the D3 table. No training, no
protected role, no remote job. Full numbers: `results/*.json`. Not an RML record; nothing was committed.

Checks: D4 reproduced the D0 pair 91.6757 / 66.9452 meV; D5 reproduced K=1 93.571 meV.

## Definitions

- Bond class of an interior bond, in this order: aromatic or double; other ring single; amide C-N;
  single sp3-sp3; single sp2-sp3; single sp2-sp2; other. Groups: rigid = first three; rotatable = sp3-sp3 and
  sp2-sp3; rest = sp2-sp2 and other.
- An SPD4 path takes its most flexible interior bond. A pair with several shortest paths takes the most rigid one.
- Peak = local maximum of the 64-bin distribution (bin = 0.127 A). Hit2 = true bin on (exact) or next to (+-1)
  one of the two highest peaks.

## D1 + D2: M1 by class (MAE of the mode bin, A; NLL in nats)

| class | SPD3 pairs | SPD3 MAE | SPD3 NLL | SPD4 pairs | SPD4 MAE | SPD4 NLL | Hit2 exact 3+4 | Hit2 +-1 3+4 |
|---|---|---|---|---|---|---|---|---|
| aromatic/double | 334215 | 0.037 | 0.17 | 136222 | 0.037 | 0.20 | 92.7% | 99.9% |
| ring single | 169671 | 0.112 | 0.83 | 53358 | 0.142 | 1.16 | 73.8% | 94.5% |
| amide | 11900 | 0.321 | 0.91 | 7043 | 0.272 | 1.59 | 80.7% | 96.7% |
| rotatable sp3-sp3 | 158382 | 0.285 | 1.32 | 221805 | 0.369 | 2.09 | 57.5% | 84.6% |
| rotatable sp2-sp3 | 159661 | 0.204 | 1.48 | 227962 | 0.243 | 1.67 | 58.0% | 87.9% |
| sp2-sp2 single | 78494 | 0.191 | 0.88 | 114910 | 0.184 | 1.09 | 82.1% | 96.9% |
| other | 6187 | 0.044 | 0.31 | 5139 | 0.075 | 0.52 | 86.3% | 98.6% |
| **rigid** | 515786 | 0.068 | 0.40 | 196623 | 0.074 | 0.51 | 86.5% | 98.1% |
| **rotatable** | 318043 | 0.245 | 1.40 | 449767 | 0.305 | 1.88 | 57.8% | 86.3% |
| **all** | 918510 | 0.140 | 0.79 | 766439 | 0.226 | 1.40 | 72.9% | 92.6% |

Unique vs several shortest paths: SPD3 0.156 vs 0.047 A; SPD4 0.254 vs 0.058 A. Rotatable pairs are almost all
unique-path. Rotatable Hit2 by SPD: exact 66.5% / 51.6%, +-1 93.4% / 81.2% (SPD3 / SPD4).

## D4: true distances for one group only (C1, SPD3+4 pairs)

| arm | dev MAE meV | gain | share of 24.73 |
|---|---|---|---|
| M1 prediction | 91.676 | 0 | - |
| true, all SPD3+4 | 66.945 | 24.73 | 100% |
| true, rigid only | 88.846 | 2.83 +- 0.13 | 11% |
| true, rotatable only | 74.069 | 17.61 +- 0.31 | 71% |
| true, rest only | 87.389 | 4.29 +- 0.16 | 17% |
| true, rotatable SPD3 only | 81.097 | 10.58 +- 0.21 | 43% |
| true, rotatable SPD4 only | 82.993 | 8.68 +- 0.20 | 35% |

The three group gains add to 24.72. The two rotatable halves add to 19.26, more than 17.61 together.
The "other" class asked for in D1 = the sp2-sp2 single row plus the other row.

## D3: torsion lookup, SPD3 (10.5M train paths, 13204 keys)

| class | lookup MAE mode / median | M1 MAE mode / median | lookup NLL | M1 NLL | torsion entropy given key (bits, max 4.17) |
|---|---|---|---|---|---|
| aromatic/double | 0.148 / 0.145 | 0.037 / 0.037 | 0.97 | 0.17 | 0.50 |
| ring single | 0.300 / 0.274 | 0.112 / 0.107 | 1.88 | 0.83 | 3.18 |
| amide | 0.448 / 0.411 | 0.321 / 0.318 | 1.28 | 0.91 | 2.18 |
| rotatable sp3-sp3 | 0.364 / 0.316 | 0.285 / 0.261 | 1.63 | 1.32 | 2.72 |
| rotatable sp2-sp3 | 0.284 / 0.238 | 0.204 / 0.190 | 1.96 | 1.48 | 3.68 |
| sp2-sp2 single | 0.358 / 0.327 | 0.191 / 0.188 | 1.61 | 0.88 | 2.88 |
| rigid | 0.205 / 0.193 | 0.068 / 0.067 | 1.27 | 0.40 | 1.42 |
| rotatable | 0.324 / 0.277 | 0.245 / 0.225 | 1.80 | 1.40 | 3.20 |
| all | 0.258 / 0.233 | 0.140 / 0.132 | 1.48 | 0.79 | 2.17 |

The key follows the request (middle bond + element, hybridization, in-ring of four atoms). It cannot tell cis
from trans or which ring an atom sits in, so it is a floor for lookup skill, not a ceiling.

## D5: K=8 cost and where the gain comes from (M3, batch 256)

| setting | dev MAE meV | share of K=8 gain kept |
|---|---|---|
| K=1 | 93.571 | - |
| K=8, all M1 dropout (cloud 91.159) | 91.223 | 100% |
| K=8, M1 dropout in last 2 blocks only | 91.382 | 93% |
| K=8, no dropout, categorical sampling only | 91.323 | 96% |

M1 share of M1+M3 time: 50%. Last 2 blocks + head: 18% of M1. Computed (not timed end to end) K=8 speed-up:
1.79x with one M1 pass and 8 samples; 1.57x with a cached trunk and 8 tail passes. The output head has no
dropout.

## Rules

Hit2 +-1 is the main measure: exact bins give only 86.5% even on rigid pairs (MAE 0.07 A, about half a bin),
so they count bin-edge jitter as misses.

1. Rigid share >= 50% and rigid M1 MAE >= 0.08 A: **no** (11%, 0.070 A). Adding the sp2-sp2 and other pairs
   gives 28%, still no.
2. and 3. Gain mostly rotatable (71%), rotatable Hit2 86.3%: **between the two thresholds, neither fires**
   (exact bins would give 57.8%). Gain-weighted over the SPD3 / SPD4 halves: 87.9%.
   Inference: it leans to the randomness side (the larger half, SPD3, has 93.4%), but weakly. Two peaks +-1
   cover up to six bins (0.76 A), a large part of the 1-4 distance range, so a high hit rate is weak evidence.
   "High entropy" is also a judgement: 3.20 bits for rotatable vs 1.42 for rigid, max 4.17.
4. Lookup within 15% of M1 on SPD3: **no** (85% worse by mode, 77% by median). No case for A-160 from D3.
5. Head-only dropout loses over half the K=8 gain: **no** (keeps 93%). Sampling with no dropout keeps 96%
   (0.10 +- 0.08 meV behind all-dropout), so the K=8 gain comes from sampling, not dropout.
