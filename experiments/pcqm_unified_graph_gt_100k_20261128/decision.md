# Decision

Close Kaggle2 run `pcqm-unified-graph-gt-100k-20261128-s42` (`v1`) with
`unified_graph_gt = NEGATIVE_UNDER_CONTRACT` and `pair_update_norm = CLOSED`.
The candidate failed the material improvement gate in [the protocol](protocol.md).

Strict comparison flagged only `runtime_certificate_scope` alongside the
declared `architecture_config_identity` difference between the standalone model
and the GPTrans backbone ([protocol arms](protocol.md#question-and-arms)).
Every recipe, data, row, target, and seed field matched, so closure proceeded
via the non-strict acceptance path.

Both arms completed 60 passes and 46,860 optimizer steps on the fixed 100K
training set. The selected EMA 0.999 checkpoints scored **204.955326 meV**
for `unified_graph_gt` and **139.440192 meV** for `pair_update_norm` across
50,000 development rows. The paired delta was **+65.515134 meV** with a 95%
paired bootstrap CI of **[+63.940797, +67.146433] meV** (2,000 draws).
Measured training process wall time was 7,557.979 s for the candidate and
10,149.811 s for the control. The job used 21,106.660 allocated T4-seconds
(5.863 T4-hours), including idle time in the observed allocation window.

The offline `tail_holdout_v1` score across 128,606 rows was **204.885826 meV**,
**+51.180097 meV** versus the 100K base (seed 43, **153.705731 meV**).
Development residual Pearson correlations were **0.614614** with
`pair_update_norm` and **0.633122** with `demol_cin`. Adding the candidate at
10% weight to the equal-weight control/`demol_cin` blend increased development
MAE from **128.400027 to 129.864404 meV**. Along this blend path the MAE is
convex with a positive right derivative at zero candidate weight, so every
positive candidate weight worsens the blend on these rows.

The measured failure mode is endpoint regression. The compact 7.62M unified
token Transformer with sparse relation bias shows severe underfitting under
the PCQM 100K recipe (+65.52 meV on development and +51.18 meV on tail relative
to their respective references). Its residual diversity did not offset its
larger errors in the tested two-expert blend.

Evidence comes from the saved strict diagnosis in `reports/`, the retrieval's
allocation ledger and development predictions, and the offline results
`tail_eval_20261128/unified_graph_gt.json` and
`tail_eval_20261128/base-100k-s43.json`, all under `D:/molgap-artifacts/`.
