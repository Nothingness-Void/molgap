# Independent PPGN 100K paired screen

**POSITIVE_UNDER_CONTRACT for replication.** Seed-42 channel-wise matrix multiplication lowered dev MAE at pass 60 and at equal elapsed training time. These are the two gates in the [frozen protocol](protocol.md). The run isolates the mixer at width 16 and six blocks, with 17,633 parameters per arm.

## Acceptance

Kaggle1 kernel `nothingnessvoid/molgap-ppgn-100k-20261201-s42`, version 1, completed on one Tesla T4. All 17 kernel output files and the remote log match the [retrieval manifest](evidence/retrieval.json). Both arms reached 60/60 passes and their traces agree across Kaggle stdout, the per-arm JSONL and summary, and the terminal checkpoints. For each arm and saved endpoint, 50,000 finite predictions have exact ordered indices 500,000–549,999. The ordered targets come from the hash-verified fixed dev shard. The prediction arrays and EMA weights match the corresponding checkpoint entries. Recomputing all four endpoint MAEs with CUDA FP32 gives bit-for-bit agreement with the Kaggle metrics.

| Comparison | Matmul MAE (meV) | Separable MAE (meV) | Matmul minus separable (meV) | Paired 95% CI (meV) |
|---|---:|---:|---:|---:|
| Pass 60 | 221.401453 | 229.437128 | −8.035656 | [−9.476450, −6.726740] |
| Each arm’s best dev (57 vs 54) | 221.359059 | 229.297370 | −7.938293 | [−9.362693, −6.632636] |
| Equal walltime (52 vs 60) | 221.664995 | 229.437128 | −7.772133 | Unavailable |

Pass-60 walltimes were 1,035.624558220 s and 904.449234427 s. At the 904.449234427 s cutoff, matmul last completed pass 52 at 898.185562180 s. Both traces and the paired summary agree on the walltime point estimate. The matmul checkpoint and published arrays retain passes 57 and 60 only. Exact pass-52 predictions or its EMA weights are needed for the walltime paired CI.

Endpoint CIs use 2,000 paired row resamples with `default_rng(42)`. The table uses logged FP32 arm MAEs and float64 paired endpoint deltas. The best-dev comparison uses each arm’s selected pass, and the intervals measure row sampling variation for this seed. [Paired evidence and full precision](evidence/paired.json)

## Cross-family residuals

The archived frozen-transfer probe provides 100K-trained GPT-T predictions with exactly matching row IDs and gap labels. Against matmul pass 60, signed-error Pearson `r = 0.625167814`. The equal-weight blend scored 170.895432 meV, +14.805851 meV versus GPT-T alone and −50.506038 meV versus matmul alone. With matmul’s best checkpoint, `r = 0.625290749` and the blend is +14.801426 meV versus GPT-T. A second aligned 100K GPT-T variant, PairUpdateNorm, also loses to its own single-model MAE when blended. The historical frozen GPT-T V4 reference and the saved 100K DeMol predictions use dev rows 100,000–149,999. The local search yielded no verified DeMol predictions from 100K training on the requested cohort. [Reference provenance and residual evidence](evidence/residuals.json)

## Decision

Replicate the matched 100K comparison with a second seed before allocating a larger run. If both gates replicate, test a matched-capacity wider pair at 100K, retain every pass’s dev predictions, and evaluate the equal-walltime frontier before considering 500K. The 65.311888 meV pass-60 gap to the aligned GPT-T reference and the worse equal-weight blend leave a substantial accuracy gap despite the within-PPGN mechanism gain.
