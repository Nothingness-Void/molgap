# DeMol-CIN 100K: late give-back test (preregistration)

2026-11-19 JST. Local RTX 5060, three serial runs. Desktop-owned diagnostic.
No Kaggle or IMS job. Reads only the fixed 100K train rows (0-99,999) and the
50K internal development rows (100,000-149,999). Official valid, test and the
tail holdout stay sealed. This file is frozen before run A starts; results go
in `decision.md`.

## Evidence

Run `pcqm-demol-cin-100k-20261118-r2-s42` (Kaggle T4, 60 passes, seed 42).

| | DeMol-CIN | pair_update_norm (control) |
| --- | ---: | ---: |
| Best EMA0.999 dev MAE | 134.635 meV, pass 35 | 139.440 meV, pass 42 |
| Final (pass 60) EMA0.999 | 138.426 meV | 139.867 meV |
| Online train MAE at pass 60 | 27.8 meV | 55.3 meV |

DeMol-CIN dev MAE rose after pass 35 while its train error kept falling.
EMA0.9999 was still falling at pass 54 (136.5 meV; 136.3 at pass 60).
Traces: `D:/molgap-artifacts/retrieved/pcqm-demol-cin-100k-20261118-r2-s42/v1/version{1,2}/<arm>/canonical_trace.json`.

## Hypothesis

DeMol-CIN overfits late in training. The late, small learning rate lets it
memorize. A schedule that finishes its decay at the best pass, or stronger
weight decay, keeps the best dev MAE and removes the give-back.

## Fixed contract

Every trial uses the r2 `demol_cin` recipe (`generated/2e8b995a.../demol_cin`):
AdamW, lr 1e-3, 4-pass warmup then cosine to 1e-6, batch 128, FP32, no TF32,
EMA 0.999 plus auxiliary EMA 0.9999, same data and development rows, best-EMA
selection. The standalone model ignores the init state bytes and builds its
weights from the recipe seed.

One change applies to all trials and is not a tested factor: Torch 2.7.1+cu128
on this machine instead of Torch 2.11 on Kaggle. The earlier local GPTrans run
(best 139.748, final 140.170 meV) against Kaggle (139.440, 139.867) shows the
platform shift is about 0.3 meV.

## Trials

| Trial | Change from r2 | Seed | Passes |
| --- | --- | ---: | ---: |
| A `a36` | cosine ends at pass 36 (28,116 updates) | 42 | 36 |
| B `wd2` | weight_decay 0.05 to 0.10 | 42 | 60 |
| C `s43` | none (noise run); new seed gives new init and data order | 43 | 60 |

Order A, B, C. If time runs out, C is reported as not run.

## Metrics

All on EMA0.999 over the same 50,000 development rows.

- best = lowest per-pass dev MAE and its pass.
- final = dev MAE at the last pass.
- give-back = final minus best.
- improvement = 134.635 minus best.
- train = online train MAE at the last pass. It is the live-weight running
  mean during the pass, not EMA error on the train set, so the train-dev gap
  is descriptive and does not prove overfitting alone.
- Controls, not retrained: pair_update_norm best 139.440 and final 139.867;
  the retained DeMol-CIN trace (134.635 best, 138.426 final).
- Report best minus 139.440 and final minus 139.867 for every trial.

## Decision rule

A trial supports "overfit is fixable" only if improvement >= 3 meV and
give-back < 1 meV. Otherwise the trial is reported as not supporting it.
If C's best differs from 134.635 by 2 meV or more, seed noise alone is large
enough to undercut a 3 meV verdict for A or B, and the report says so. If C is
not run, noise is unmeasured and the report says that.
