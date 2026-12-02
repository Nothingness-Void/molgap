# Stage 1A pair-cosine decision

**NEGATIVE_UNDER_CONTRACT. STOP Stage 1A: real 3D pair targets do not beat the pure-2D teacher control.**
Real 3D beat scratch and shuffled 3D, but lost to the 2D teacher by 3.494 meV (95% CI 2.611 to 4.371).
The protocol needs a win over all three controls, so the hypothesis is not supported.

## Acceptance

Kaggle3 kernel `nvoid912/molgap-stage1a-pair-distill-t4x2-100k-20261202-s42` version 1 ended COMPLETE on two Tesla T4 GPUs.
All four arms ran 60 of 60 passes. All four share one initialization digest
(`e8151a69c98423fc8cf9fdee32d531e5163f6273b3fa659fcb3c1408d9480330`). Each wrote 50,000 finite dev predictions.
The dev shard hash matched the pinned value and its source rows are exactly 500,000..549,999.
Stored predictions give the same MAE as the training logs. Our own 10,000-draw bootstrap (seed 42) recomputed the kernel's `decision.json`
from the stored predictions and matched it to the last digit (same random stream, so a recomputation, not a new draw).
[Verified evidence](evidence/verified_evidence.json) · [Kernel decision](evidence/kernel_decision.json) · [Retrieval hashes](evidence/kernel_retrieval.json)
Retrieval used the unbound kernel route, so no run-keyed acceptance record exists. This is a single-seed development result.
Tail holdout, official valid and test were not read.

## Results

| Arm | Pass-60 MAE (meV) | Best MAE (meV, pass) | s/pass (train) | Arm wall (s) |
|---|---:|---:|---:|---:|
| scratch | 150.397 | 149.806 (50) | 72.66 (60.25) | 4,360 |
| teacher_2d_cos | 143.748 | 143.339 (41) | 72.96 (60.53) | 4,378 |
| shuffled_3d_cos | 148.466 | 148.179 (43) | 72.77 (60.39) | 4,366 |
| real_3d_cos | 147.242 | 146.873 (41) | 72.68 (60.30) | 4,361 |

Each GPU ran its two arms in series, so the kernel log shows 8,932 s (2 h 29 min) end to end.
The auxiliary loss adds under 0.5% to pass time.

| Paired difference (pass 60) | Delta (meV) | 95% CI (meV) |
|---|---:|---:|
| real 3D − scratch | −3.155 | [−4.049, −2.255] |
| real 3D − teacher 2D | +3.494 | [2.611, 4.371] |
| real 3D − shuffled 3D | −1.224 | [−2.089, −0.348] |
| teacher 2D − scratch | −6.649 | [−7.579, −5.729] |
| shuffled 3D − scratch | −1.931 | [−2.847, −1.034] |

## Reading

Most of the gain is not 3D. The 2D teacher targets give 6.6 meV, twice the real 3D gain.
Shuffled targets still give 1.9 meV, so part of any gain is plain regularization from an auxiliary loss.
Real 3D adds only 1.2 meV over shuffled, and it is 3.5 meV worse than the 2D teacher.
The teacher saw 500K rows, so transfer of its topology view is the better explanation.
By teacher-error band, the real-vs-teacher loss comes from the easy rows: +17.7 meV on the 38K rows with teacher error under 200 meV,
and −41.5 meV on the 12K rows at or above 200 meV. Real 3D helps the hard tail a little but pays more on the easy bulk.
Real 3D beats the teacher only for gap at or above 6 eV (160.5 vs 162.5 meV). It loses in every other gap, atom-count and ring slice,
most for gap below 4 eV (297 vs 268 meV) and gap 4-6 eV (132 vs 127 meV). Its gain over scratch is −5.0 meV for acyclic or one-ring molecules and −1.4 meV for 2-3 rings.
The 181 molecules with 4 or more rings gain most (−33.7 meV), but the 2D teacher gains −41.1 meV there. Error rows are highly shared
(real vs teacher error correlation 0.78), so the arms differ by small shifts, not different failures.
The error bands use scratch or teacher error to split rows, so they are descriptive and carry a regression-to-mean bias.

## Next

Do not extend Stage 1A on these results. A later test of pair targets should compare against the 2D-teacher arm first.
