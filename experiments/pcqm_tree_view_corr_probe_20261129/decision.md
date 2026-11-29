# Decision: tree-view residual-correlation probe (2026-11-29)

Facts only. Wording is limited to this setting: one LightGBM config, one seed,
450K fit rows, 44 graph experts at 500K scale, dev rows 500000..549999.
Protocol and rule: [protocol.md](protocol.md), frozen in commit before any feature build.

## What ran (as frozen, one run, no rerun)
- Features: 217 RDKit descriptors + Morgan count r2/2048 (2,265 columns). Built for
  rows 0..549999 in 455 s wall (6 workers). 1.5 GB outside Git.
- Model: LightGBM 4.7.0, L1 objective, 255 leaves, lr 0.05, 2000 rounds, seed 42.
  Fit rows 0..449999. Early-stopping rows 450000..499999. Early stopping did not
  trigger; the 2000-round cap was reached (best iteration 2000). Train wall 251 s.
- Dev MAE 205.77 meV (early-stopping slice 202.30 meV). The four named experts:
  97.4 / 97.9 / 101.9 / 100.0 meV. The tree MAE is about 2.1x the experts'.
- Total measured wall: about 13 min (estimate was 30-70 min).
- No tail, official valid or test row was parsed. Tree labels match the CSV
  (max diff < 1e-5 eV) and the expert loader's rows.

## Signed-residual correlation, tree vs 44 experts (dev MAE of tree: 205.77 meV)
| set | n | mean r | min r |
|---|---:|---:|---:|
| all experts | 44 | 0.466 | 0.434 |
| GPT-T | 19 | 0.462 | 0.434 |
| DeMol | 5 | 0.457 | 0.443 |
| Cutlass/GRIT | 2 | 0.453 | 0.444 |
| K1 | 18 | 0.473 | 0.435 |

Max over the 44 is 0.513, median 0.465. Against the four named experts: 0.443
(droppath010), 0.443 (no_droppath), 0.470 (K1 muon wd1e5 s42), 0.453 (total-budget
16x256). Mean pairwise r among those four experts: 0.876.

Frozen rule: "different view" = mean r < 0.80. Result: 0.466 < 0.80, so the rule
is met in this setting.

## Equal-weight ensembles, dev MAE (meV), no fitted weights
| size | best set from the 4 experts | best set with the tree added |
|---|---|---|
| 2 | 95.07 (droppath010 + K1 wd1e5) | 135.17 (no_droppath + tree) |
| 3 | 93.74 (droppath010 + no_droppath + K1) | 115.52 (droppath010 + no_droppath + tree) |
| 4 | 93.33 (all four) | 107.11 (droppath010 + no_droppath + total-budget + tree) |

Mean of all 5 (4 experts + tree): 102.87 meV, against 93.33 for the 4 experts alone.
Every equal-weight set that contains the tree has a higher dev MAE than the
same-size best expert-only set, and than the best single expert (97.43 meV).
Exploratory, all 44 experts: best 2-set with the tree 135.17, best 3-set 115.42.

## Caveats
- The rule is met, but the tree is a weak model (dev MAE 205.77 meV). The 2026-11-27
  SMILES probe showed that a weak model can show low correlation for that reason alone.
  This probe cannot separate "different view" from "weak model".
- Equal weights cannot use a weak low-correlation member well. Weighted or stacked
  use was not tested here, and no weights were fitted on dev rows.
- Dev rows chose the experts' checkpoints, so expert dev MAE is optimistic. The tree
  used no dev rows for fitting, stopping or selection.
- One seed, one config. The tree did not stop early, so more rounds were not tried.

## Result
Met the frozen correlation rule (mean r 0.466 < 0.80). Equal-weight blending with
the tree gave no dev MAE gain over expert-only sets. No follow-up is released by this
probe. Files: `results/analysis.json`, `results/train_result.json`, logs; per-row dev
predictions in `D:/molgap-artifacts/tree_view_probe_20261129/development_predictions.pt`.
