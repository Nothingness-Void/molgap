# Decision: polar-H nodes plus H auxiliary heads in the front (500K)

**NOT_ADOPTED** (frozen rule of `protocol.md`). Scored once, 2026-12-24; numbers in `result.json`, runs in
`evidence/local_run.json`. The polar-H front recipe stays without auxiliary heads. No gain was shown; this does not
show that the heads do harm.

## Result (dev rows [501000, 550000), K=1, final EMA; new chain minus stored polar C1, meV, negative favors new)

| Seeds | Delta | 95 % interval | New MAE | Stored MAE |
|---|---:|---|---:|---:|
| 45 and 46 (decides) | +0.314 | [-0.174, +0.809] | - | - |
| 45 | +0.350 | [-0.429, +1.125] | 89.813 | 89.464 |
| 46 | +0.278 | [-0.281, +0.869] | 90.018 | 89.740 |

## Limits

- New fronts ran compiled on a local RTX 5060 (torch 2.7.1); comparator fronts ran eager on Kaggle T4 (torch 2.11).
- Two seeds. The interval covers dev-row sampling only, not init, platform or retraining noise.
- Dev rows have been read many times in this project.
- 500K only. It does not compare with the H-auxiliary chain on a heavy topology (other seeds) and says nothing at 3.25M.

## Attribution

- **Validity.** For the C1 stage, `score.py` asserted equal M2 weights, norm, data, source, seed, batch, passes,
  precision, learning rate, EMA, denoise weight and compile mode against the stored polar C1, and a different front.
  It does not check the front configuration; `smoke.py cpu` compares that (passed per `PROGRESS.md`; output not kept).
  The trajectory pins `0ec6c9152`; the code that ran is `279f0fc28` (front-identity lookup in `c1.py`, changed before
  any job started). All fronts reached 35 passes and all C1 runs 20. No early stop, no snapshot choice.
- **Train and dev (post hoc, not promotional; new against stored, seeds 45 / 46).**

  | Metric | New | Stored |
  |---|---|---|
  | Front dev distance MAE | 0.2592 / 0.2590 | 0.2604 / 0.2590 |
  | Front dev pair cross-entropy | 1.205 / 1.204 | 1.190 / 1.185 |
  | Front train cross-entropy, last pass | 0.921 / 0.922 | 0.872 / 0.874 |
  | C1 train Gap L1 (normalized), last pass | 0.0529 / 0.0534 | 0.0531 / 0.0535 |

  Higher cross-entropy with similar distance MAE was also seen with the heads on a heavy topology. It is compatible
  with the auxiliary loss competing with the distance loss; it does not identify it. No Gap gain followed.
- **Heads against platform and compile.** `insufficient_evidence`: all changed together. The cheapest falsifier is a
  polar front without heads, trained compiled on the same card. The frozen decision does not require it.
- **Polar-H nodes already carrying what the targets teach**, and **retraining noise**: `insufficient_evidence`.
- **Slices and calibration.** Not analysed.

## Cost and roles

Local RTX 5060, wall hours from the scheduler records: smoke 0.05; front 1.43 / 1.41; C1 0.95 / 0.95 (seeds 45 / 46).
Train rows [0, 500000) trained; dev rows read. Tail holdout v1, official validation and test were not read. Nothing
was uploaded.
