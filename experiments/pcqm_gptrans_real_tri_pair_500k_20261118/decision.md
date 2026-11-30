# Terminal decision: GPTrans Real-Atom Triangle Pair, 500K

Job `pcqm-gptrans-real-tri-pair-500k-20261118-s42` (`nothingnessvoid/molgap-gptrans-real-tri-pair-500k-20261118-s42`, kernel id 145712047). Fixed same-job pair; identical `gptrans.pt` init and sampler; seed 42.

`pair_update_norm` closes **CLOSED** (reference). `real_tri_pair` closes **NEGATIVE_UNDER_CONTRACT**, `failure_mode: below_gate`.

| Arm | Selected pass | Selected dev EMA MAE/meV | Pass-60 dev EMA MAE/meV |
|---|---:|---:|---:|
| `pair_update_norm` | 51 | 101.278879 | 101.482451 |
| `real_tri_pair` | 44 | 100.621663 | 101.168908 |

## Facts

- Both arms completed 60 passes / 234,360 steps / 29,998,080 presentations over two Kaggle sessions (`v1` to pass 40, `v2` to pass 60).
- Saved `development_predictions.pt` from `version2/{pair_update_norm,real_tri_pair}`: `source_idx` and `target_eV` are byte-identical across arms (50,000 rows; `source_idx` sha256 `4299750a…f37b2`, `target_eV` sha256 `5a8ef02a…95b9a2`). Both `development_predictions.pt` SHA256s match their `output_manifest.json` (`pair_update_norm` `3243e225…c0e52`, `real_tri_pair` `19c405a0…13c14`).
- Selected-EMA paired row bootstrap (`molgap.router.paired_bootstrap_mean`, `|real_tri_pair - y| - |pair_update_norm - y|`, `n_bootstrap=2000`, `seed=20261122`, 50,000 aligned rows): **delta = -0.657214980 meV**, **95% CI [-1.178557780, -0.115650501] meV**, `probability_better = 0.9915`.
- Trajectory (canonical traces): Pass-40 same-pass EMA delta -1.7165 meV (passed the -1.5 meV `v2` continuation gate); Pass-60 delta -0.3135 meV; selected-EMA (min) delta -0.6572 meV; lowest-EMA snapshot control pass 51 / candidate pass 44. The early gain fades toward the endpoint and settles near -0.3 to -0.7 meV.
- Evidence file: [evidence/dev_analysis.json](evidence/dev_analysis.json).

## Gate

Frozen in [protocol.md](protocol.md): `real_tri_pair - pair_update_norm <= -3.0` meV on the selected EMA dev MAE **and** paired 2000-bootstrap 95% upper bound `< 0`. The point estimate (-0.6572 meV selected, -0.3135 meV at pass 60) misses the -3.0 meV material gate by more than 2.3 meV. `POSITIVE_UNDER_CONTRACT`/`READY` are excluded regardless of the interval. Although the paired 95% CI excludes zero (favorable direction), the effect is far below the material gate, so the arm closes `NEGATIVE_UNDER_CONTRACT` with `failure_mode: below_gate` ("favorable direction but below the material gate").

## Attribution

The asymmetric low-rank real-atom triangle pair update produced a small but consistently favorable early gain (Pass-40 -1.72 meV) that decayed to -0.31 meV at pass 60 and -0.66 meV at the selected EMA. At 500K the extra triangle-pair capacity neither closed the -3.0 meV material gate nor approached it; the gain is real in direction but not material at this scale, matching the "node-to-pair outer products already capture sufficient path geometry at 500K" prior. Bilateral added modeling capacity at layers 2, 4, 6, 8, 10 did not convert the 100K structural advantage into a 500K material improvement.

## Scope

One seed (42), one init per arm, 500K, internal development role. No tail-holdout or official validation/test role was read, scored, or referenced. No adoption, successor, retry, full training, or additional protected-role use follows. Tail holdout remains unscored (one score per model).

## Runs archive
The prospective trajectory snapshot `5224ba52c4925bb55b967b68a944f41ff4ef9399f42f0d11587d188a9fc13e0d` is missing on this worktree, so `runs/` stays archived on `codex/exp/gptrans-real-tri-pair-500k-20261118` and is not fabricated here.
