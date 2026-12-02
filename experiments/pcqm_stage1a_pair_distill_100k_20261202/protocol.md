# Stage 1A pair-cosine falsification

Can frozen P1 3D representations improve a pure-2D GPTrans-T student beyond topology-teacher transfer and an equally weighted shuffled-target control? Prior DFT distance supervision and P1 modality dropout yielded small gains. The same frozen P1 checkpoint is used for both teacher modes.

## Data and training

Train on source indices [0, 100000) and evaluate on [500000, 550000). The teacher was trained on [0, 500000), including all student training rows. The 2D teacher arm controls for transfer from that larger training cohort. This is a single-seed comparison on the specified historical development role. Teacher extraction only covers student training rows. Tail holdout, official valid, and test are excluded.

Compare gap L1 alone (scratch) to gap L1 plus 0.2 times pooled pair MSE against pure-2D teacher, same-molecule same-hop shuffled 3D teacher, or real 3D teacher cosines. Each target is the cosine between two final-layer real-atom vectors at exact undirected shortest-path distance 1 or 2, counted once. Shuffling is fixed at seed 42 and preserves each molecule and hop's target multiset. Singleton groups are unchanged. The same 32-dimensional linear projection applies to both endpoints. Inference uses only the backbone and never receives pair targets or geometry.

All arms share seed 42, identical GPTrans-T BondLocal + PairNorm initial weights and batch order, FP32, AdamW with peak LR 0.001 and weight decay 0.05, gradient clipping at 1.0, 60 full passes, four warmup passes and cosine decay to 0.000001, and backbone EMA 0.999.

## Decision and release

Primary endpoint is pass-60 EMA development MAE in eV. Minimum-development-MAE EMA is saved as a secondary endpoint. For each control compute real 3D minus control on aligned per-molecule absolute errors, with 10,000 paired molecule bootstrap draws and a two-sided percentile 95% interval at seed 42. Support Stage 1A only if real 3D MAE is lower and the upper bound is strictly below zero against all three controls.

Release requires all four arms to finish a two-pass RTX 5060 full-cohort smoke with finite gradients, falling gap loss, falling auxiliary MSE for the real and 2D teacher arms, peak VRAM below 8 GB and conservative T4 walltime at most eight hours.

The implementation uses batch size 256, fixed size-sorted membership with seed-shuffled ties, and a new seed-derived batch order each pass. Deterministic pure-2D evaluation keeps the checkpoint reload check exact. The T4 planning estimate sums each GPU worker pair's slower full-cohort smoke pass plus two seconds for the resumable checkpoint per arm, scales the slower pair by 2.5 for 60 passes, then adds 300 seconds for setup. The kernel asserts exactly two Tesla T4 devices, runs scratch+teacher_2d_cos on GPU 0 and shuffled_3d_cos+real_3d_cos on GPU 1 concurrently, fails on either worker's non-zero exit, and merges the four per-arm summaries in one finalization step that also writes the paired decision. Local and Kaggle CPU backbone digests are both recorded in `run_provenance.json`; the scientific invariant is that all four Kaggle arms share one bit-identical initialization digest. The kernel embeds the commit-bound source and mounts the two Kaggle3 fixed mirrors and the private version-1 pair targets.
