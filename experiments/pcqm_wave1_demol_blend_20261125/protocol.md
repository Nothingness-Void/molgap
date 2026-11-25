# Wave 1 retained-prediction DeMol blend

## Evidence and question

- Kaggle1 147144978/v2 supplies a 60-pass fast FP16 GPTrans 2D anchor. Its saved parity comparison with FP32 showed a 0.427 meV improvement with a 95% row interval crossing zero. This supports a secondary anchor check.
- Kaggle2 147145060/v2 supplies the regularized DeMol 2D prediction. Extending its separate GPTrans 128-batch recipe from pass 60 to pass 200 improved the endpoint by 0.633 meV with the paired interval crossing zero. Longer training has a weak case from this job.
- Kaggle3 147145126/v2 supplies the common GPTrans 2D anchor and DeMol 3D member. Its published GPTrans 3D + DeMol 3D mean improved on either member but left the equally sized 2D-member comparison unmeasured.
- The accepted [GPTrans split-ensemble decision](../pcqm_gptrans_split_ensemble_500k_20261112/decision.md) motivates controlling member count, and supplies context across a different scale and endpoint.

Does the retained DeMol 3D member improve a two-member blend relative to the retained regularized DeMol 2D member, with the same GPTrans 2D anchor and weights?

## Frozen scoring and decision

[A001 inputs](inputs.json) pins exact attempt versions, source, four prediction artifacts and the label digest. On CPU, verify all SHA-256s, exact ordered source indices [100000,150000), bit-identical float32 Gap labels and finite predictions. Compute in float32 the 50/50 arithmetic mean of the anchor and each DeMol member. Compute MAE and paired per-row error differences using the pinned Wave 1 bootstrap (2,000 draws, seed 20261124). The signed primary delta is MAE(GPTrans 2D + DeMol 3D) minus MAE(GPTrans 2D + regularized DeMol 2D), in meV. Report both member MAEs, blend MAEs and the paired 95% interval. Repeat the same contrast using the pinned Kaggle1 fast FP16 anchor as descriptive sensitivity. No weight fitting or gate change.

Nominate the 3D combination for a separately controlled validation only if primary delta is at most −1.0 meV and the interval upper bound is below zero. Otherwise do not nominate it; retain the 2D blend as the simpler reference. A pass is preliminary when the secondary delta changes sign. The gate is a value screen for this diagnostic.

## Scope and closure

Only the existing internal 50K development predictions and labels are consumed for the route decision. The same rows were used for member checkpoint selection. A difference can also reflect regularization, run recipes, or selected epoch. This comparison identifies the effect of exchanging fixed predictions on these rows. It does not identify the training effect of geometry. No model forward, training, held-out access, or accelerator allocation. CPU process and wall times are measured in the scorer. Close as NO_TRAIN through the RML terminal pipeline; retain the inputs, result, comparison scope, observed role and cost, and decision. A controlled follow-up requires the same registered DeMol family and recipe, changing only the coordinate input, with a frozen common GPTrans anchor and an independently authorized evaluation role.

