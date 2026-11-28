# IMS 100K pure-2D route screen

Compare four seed-43 arms on the pinned OGB 100K train and 50K internal development split.

| Arm | Model | Comparison |
| --- | --- | --- |
| `base-100k-s43` | 12-layer BondLocal+PairNorm GPTrans-T | Shared reference |
| `clg-self-100k-s43` | Block-9 gate with two current-state branches | Measures the effect of adding the gate |
| `clg-shallow-100k-s43` | Same gate with block-3 output as its second input | Tests whether shallow states help beyond the matched self gate |
| `motif-site-100k-s43` | Standalone local GINE and attachment-site motif Transformer | Tests the motif architecture against GPTrans-T |

The GPTrans arms load the same frozen `s43.pt` backbone. Both gate arms use eight per-atom two-way competitions and a zero-initialized output projection. MotifSiteGNN initializes from seed 43. Its recipe initialization digest binds the IMS worker's fixed placeholder tensor.

Train each arm for 60 passes and 46,860 updates at batch size 128 in FP32 with TF32 disabled. Select by best internal development EMA Gap MAE. Use only OGB atom and bond features. Official validation, test, and `tail_holdout_v1` stay sealed during this screen.

Run in the declared order on one A100 with an eight-hour allocation and a 5,400-second start budget per arm. Use the serial summary, selected checkpoints, and train logs to verify completion, then compare development Gap MAE and measured runtime. A pause or skip leaves the affected comparison pending.
