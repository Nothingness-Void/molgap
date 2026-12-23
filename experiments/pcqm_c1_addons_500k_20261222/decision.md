# Decision: C1 structure additions and C1 recipe change (500K, Kaggle dual T4)

Verdict under the frozen rule in `protocol.md`: **`DROP` for both lanes**. Scored once, 2026-12-23, `result.json`. Dev rows
[501000,550000), 49,000 molecules, C1 K=1 final EMA, paired block bootstrap. No tail, official valid or test row was read.

| Lane | dev MAE | minus stored m2s43 B (91.972) | 95 % CI | verdict |
|---|---:|---:|---|---|
| structure | 92.041 | +0.069 | [-0.206, +0.328] | DROP |
| recipe | 92.288 | +0.315 | [-0.149, +0.922] | DROP |

The structure null is a trained null: the log's `ADDON_WEIGHTS` shows every added weight left zero (RMS: degree scaler
0.056, edge gate 0.037, centrality 0.0071, walk encoder 0.020). The recipe lane re-drew batch members each pass (`REDRAW`
lines in the log). Both lanes finished 20 passes (kernel `nothingnessvoid/molgap-c1-addons-500k` v1, source `defe548a2`).

Both bundles are closed as a whole; no item-by-item rescue (frozen rule).

Limits: one M2 seed, one batch seed, one stored control run from another kernel. This says nothing about the items on the
front, on M2, or at full scale.

Record errata (the frozen prospective record is not edited): its `changed_mechanism` text describes distillation, which is
wrong for this experiment (the change is the two bundles above); its action id says `kaggle3` but the kernel ran on kaggle1.
