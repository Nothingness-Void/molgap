# When does distance supervision help frozen-front C1?

The existing fixed 0.5 vs 0.1 job (bc581d6be) tests attenuation, not
removal or timing. Its outcome is unknown and it is not a selection set.
TGT (Hussain et al., ICML 2024, p.18) uses 0.1 with a different scale.
Dey et al. (arXiv:2401.16299, Table 1) show auxiliary transfer can hurt
on other molecular tasks. Neither predicts an optimum here. A pretrained
M2 may already retain enough geometry; late CE could compete with Gap
updates, or conversely prevent forgetting.

## Two same-kernel comparisons

All four lanes share arm.json. The single-stage output basename selects
the schedule in schedules.py. Passes are one-based; zero multiplies CE
by zero without changing the forward graph or dropout draws.

| Kernel | Control (passes 1-10 / 11-20) | Candidate | Delta |
|---|---|---|---|
| kaseichou/molgap-c1-aux-off-500k-s42 | always 0.5 / 0.5 | never 0 / 0 | never - always |
| nvoid912/molgap-c1-aux-timing-500k-s42 | late 0 / 0.5 | early 0.5 / 0 | early - late |

Removal is the primary screen. Timing is a separate mechanism check:
equal active pass counts, not equal learning-rate-weighted exposure under
cosine decay. No gradient-conflict claim, cross-kernel ranking, independent
seed claim, or automatic adoption. A timing win alone does not beat stock.

## Fixed contract

- Heavy M1_molmean 35-pass EMA SHA-256
  `f00ebc9888203c730f9dafc8402f1b7000b010ac661bdf2d955e3fa21c196e2f`;
  accepted M2_sigma015 50-pass EMA
  `00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68`.
  Only these two weights are added privately. Do not retrain either stage.
- Reuse ExpectedTask C1, frozen front with training dropout, seed 42,
  FP32, 64 bins, molecule-mean CE, normalized Gap L1, batch 256, same
  order and pass seeds, AdamW 0.000275 to 0.000001 cosine, WD 0.05,
  clip 1, EMA 0.999. Train fixed [0,500000) for 20 passes, 39,080
  updates, 10M presentations. Mount existing fixed and DFT mirrors.
  Only [501000,550000) enters dev batches and metrics; the fixed loader
  maps the containing shard. Pure 2D inference. No tail, official valid,
  test, selection or shadow roles. No intermediate selection.
- Each dual T4 job: estimated 3.1 wall hours / 6.2 device hours, cap 6
  wall hours. Queue and CPU hours unknown. Retain both kernel receipts,
  source, config, checkpoints, trace and predictions. Resume only a
  verified pause from the last atomic full-pass checkpoint of that lane;
  absolute pass selects weight, no schedule restart.

## Scoring

After pinned retrieval, check provenance, schedule, final EMA digest and
aligned row IDs/labels. Run score_pair.py off or timing with the respective
run directory. Pass-20 EMA K=1 absolute Gap errors, candidate minus control
in meV; percentile 95% paired bootstrap of 49 consecutive 1,000-row blocks
with replacement, 2,000 draws, NumPy seed 0. Require delta <= -1.0 meV and
upper bound < 0. Otherwise stop that contrast; incomplete or invalid data
are inconclusive. A removal win nominates independent replication. A timing
win nominates a direct early-vs-stock test only. These are exploratory
screens, not simultaneous confidence guarantees. Record both results even
if only one passes. Keep the fixed 0.1 decision independent.
