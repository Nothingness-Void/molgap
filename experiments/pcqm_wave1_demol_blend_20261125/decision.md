# Wave 1 DeMol blend decision

**NO_TRAIN, below the 1.0 meV nomination gate.** Keep the GPTrans 2D + regularized DeMol 2D blend as the simpler reference. The 3D member improved both fixed blends, falling 0.030 meV short of the primary point-estimate gate.

| Fixed GPTrans anchor | With DeMol 2D | With DeMol 3D | 3D minus 2D | 95% paired row interval |
|---|---:|---:|---:|---:|
| Kaggle3 GPTrans 2D (primary) | 127.625 | 126.655 | -0.970 | [-1.447, -0.474] |
| Kaggle1 fast FP16 GPTrans 2D (sensitivity) | 127.447 | 126.489 | -0.958 | [-1.433, -0.443] |

All values are Gap MAE or MAE difference in meV on the same 50,000 internal development rows. The primary 2D blend is 5.375 meV better than its standalone DeMol member. Cross-family complementarity is the larger observed gain.

## Attribution and next decision

Both anchors give a similar small 3D-member advantage. Candidate DeMol checkpoints differ in geometry, training recipes and selected pass (60 vs 50). The paired interval measures row uncertainty for fixed predictions; it does not measure seed variance, isolate geometry, or validate a new cohort. The model pairs also differ in feature cost, which was not measured here. Defer a new geometry run under this gate. If independent evidence warrants it, compare 2D with ETKDG 3D in the same registered DeMol recipe at fixed seed, budget and selection rule, using the same GPTrans anchor and separate role authority.

[Protocol](protocol.md) · [Input pins](inputs.json) · [Scored results](results.json)
