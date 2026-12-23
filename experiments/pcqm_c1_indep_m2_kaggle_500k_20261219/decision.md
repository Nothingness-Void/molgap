# Decision: C1 members from independent M2 starts, same platform (500K, Kaggle dual T4)

Verdict: **PASS (`POSITIVE_UNDER_CONTRACT` / `KEEP`)** under the frozen rule in `protocol.md`.
All eight C1 members across four independent M2 starts (seeds 42, 43, 44, 45) trained on the same platform (Kaggle T4) with the same frozen M1 front (`m1_heavy.pt`, sha256 `39c5563bb4ea14b9c3f380e04ba595b3a5de2eade5af4fda55c46c4be8f95732`, verified unchanged in all eight runs). Both primary gates (G1 and G2) and the validity check pass cleanly.

## Result (dev rows [501000, 550000), 49,000 molecules, final EMA, K=1; `result.json`)

### Single-member MAE (meV, Valid gate: max abs deviation <= 1.5 meV)
| M2 start | Stage B (C1 seed 42) | Stage C (C1 seed 43) | Control pair (B+C) | Control resid corr |
|---|---:|---:|---:|---:|
| `m2s42` | 93.233 | 93.190 | 92.912 | 0.9918 |
| `m2s43` | 91.972 | 91.781 | 91.576 | 0.9919 |
| `m2s44` | 91.900 | 91.811 | 91.518 | 0.9911 |
| `m2s45` | 91.957 | 92.102 | 91.704 | 0.9916 |

Mean single-member MAE: `92.243 meV`, max abs deviation `0.990 meV` (<= `1.5 meV`, **Valid = true**).
Mean of four same-M2 control pairs: **`91.928 meV`**, mean residual correlation **`0.9916`**.

### Six cross-M2 pairs (both C1 seed 42, Stage B)
| Cross pair | Pair MAE (meV) | Residual corr |
|---|---:|---:|
| `m2s42+m2s43` | 90.828 | 0.9536 |
| `m2s42+m2s44` | 90.814 | 0.9528 |
| `m2s42+m2s45` | 90.846 | 0.9529 |
| `m2s43+m2s44` | 90.193 | 0.9529 |
| `m2s43+m2s45` | 90.093 | 0.9533 |
| `m2s44+m2s45` | 90.132 | 0.9539 |

- **G1 = PASS**: cross-pair mean `90.484 meV` vs control-pair mean `91.928 meV`, paired delta **`-1.443 meV`**, widest row-block 95% CI **`[-1.630, -1.244] meV`** (`molgap.router.block_bootstrap_widest`, blocks 1000/2000/5000, clearing `<= -1.0 meV` and upper CI `< 0`); all six cross pairs individually beat `91.928 meV`.
- **G2 = PASS**: cross-pair mean residual correlation **`0.9532`** vs control-pair mean **`0.9916`**, delta **`-0.0383`** (threshold `<= 0.9766`, i.e. `-0.015`).

### Report only (non-gating)
- Four-member independent-M2 ensemble (C1 seed 42 from each of 42/43/44/45): **`89.535 meV` (K=1)**, **`89.153 meV` (K=8)** (drops `2.708 meV` below the single-member mean).
- Against the earlier closed shared-M2 four-member ensemble on `c1@fine` (`90.406 meV` K=1): delta `-0.871 meV`, 95% CI `[-1.731, +0.085]`.
- Sensitivity check (non-gating): `m2s42` ran ~1.2 meV higher than `m2s43/44/45` (`93.23/93.19` vs `91.78–92.10`), within the frozen `1.5 meV` validity window; excluding `m2s42`, the remaining three cross pairs (`90.093–90.193`) still beat the three control pairs (`91.518–91.704`) by `-1.46 meV` with correlation `0.9534` vs `0.9915`.

## What it means
Independent M2 pretraining per member genuinely lowers residual correlation (`0.9916 -> 0.9532`) and delivers a `-1.44 meV` pairwise ensemble gain on the same platform, confirming the earlier cross-platform single-seed observation (`-1.51 meV`) and aligning with the full-scale 3.25M Colab three-model result (`-2.047 meV` on `tail_holdout_v1`).

## Limits
- All eight C1 members share one frozen M1 front (`m1_heavy.pt`); independent fronts are not tested here.
- GPU kernels are non-deterministic; four independent M2 starts bound the init variance.
- `m2s45` Stage C hit the 10.5 h wall cap at pass 19/20 in slot2 v2 (`PAUSED.json`, exit 2) and completed pass 20/20 in slot2 v3 resume (`12.6 min`, exit 0).
- Tail holdout v1, official validation, and official test were never read.

## Registration
Prospective trajectory `T-pcqm-c1-indep-m2-kaggle-500k-20261219` registered before training (`rml/trajectory.json`). Outcome `POSITIVE_UNDER_CONTRACT`, `effect_meV` `-1.4432`, `ci_meV` `[-1.6303, -1.2442]`, `failure_mode` `null`.
Role use: official train prefix `[0, 500000)` read/trained; development `[501000, 550000)` consumed once for verdict (no checkpoint selection); tail holdout v1, official validation, and test untouched.
Measured wall cost (Kaggle account `nothingnessvoid`, dual T4): `slot1` v2 `9.7253 h` (2 lanes complete), `slot2` v2 `9.9257 h` (`m2s44` complete, `m2s45` paused at pass 19/20), `slot2` v3 resume `0.2096 h` (`m2s45` pass 20/20 complete); total `19.8606 h` wall.
