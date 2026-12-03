# Matched 500K Stage 1B decision

**KEEP · POSITIVE_UNDER_CONTRACT.** Uniform 3D CCMD beats matched 2D teacher CCMD, and Q1 15% 3D CCMD beats scratch. Both preregistered pass-60 comparisons have a negative 95% CI upper bound. The protocol specifies no minimum effect size. Carry both findings forward for separately authorized replication.

Both Kaggle v1 sessions completed on two Tesla T4s each. All four arms completed 60 FP32 passes at batch 256 with shared initialization `a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b`. The saved predictions and best/final checkpoints agree with the retained training states. All four development label arrays exactly match rows `[500000, 550000)` in the pinned shard. [Verified evidence](evidence/verified_evidence.json) · [Kaggle 1 receipt](evidence/k1_kernel_retrieval.json) · [Kaggle 2 receipt](evidence/k2_kernel_retrieval.json)

| Arm | Pass-60 MAE (meV) | Best MAE (meV), pass | s/pass | Arm pass wall (s) | Session wall (s) |
|---|---:|---:|---:|---:|---:|
| Scratch | 101.719009 | 101.213871, 47 | 331.482 | 19,888.938 | 20,316.729 |
| 2D teacher | 100.986805 | 100.305079, 39 | 342.522 | 20,551.315 | 20,669.127 |
| Uniform 3D | 100.273900 | 99.483466, 41 | 340.481 | 20,428.889 | 20,669.127 |
| Q1 15% 3D | 100.597032 | 100.063985, 46 | 336.485 | 20,189.105 | 20,316.729 |

Arm wall is the sum of training and evaluation pass timers. Session wall runs through the final Kaggle log event. Kaggle 1 used 5.741 h and 11.483 T4 device-hours. Kaggle 2 used 5.644 h and 11.287 T4 device-hours. Both met the 10 h wall and 20 T4 device-hour budgets. Q1 kept 75,000 rows, covering 94.232% of signed net 3D gain and 64.440% of positive 3D gain.

| Pass-60 comparison | ΔMAE (meV) | 95% paired CI (meV) | Scope |
|---|---:|---:|---|
| Uniform 3D − 2D teacher | −0.712905 | [−1.278977, −0.164561] | Kaggle 1 primary |
| Q1 15% 3D − scratch | −1.121977 | [−1.678833, −0.561303] | Kaggle 2 primary |
| 2D teacher − scratch | −0.732204 | [−1.325328, −0.145086] | Cross-session secondary |
| Uniform 3D − scratch | −1.445109 | [−2.002376, −0.880166] | Cross-session descriptive |
| Q1 15% 3D − 2D teacher | −0.389773 | [−0.968961, +0.167281] | Cross-session descriptive |
| Q1 15% 3D − uniform 3D | +0.323132 | [−0.231507, +0.879131] | Cross-session descriptive |

Intervals use 10,000 paired development-row draws with seed 42. The Q1 result measures sparse 3D CCMD against scratch. The value of Q1 row selection at 500K remains open because the design has no matched random 15% arm.

| Descriptive slice | Rows | Scratch | 2D teacher | Uniform 3D | Q1 15% 3D |
|---|---:|---:|---:|---:|---:|
| Non-aromatic | 12,712 | 148.215 | 149.914 | 146.721 | 147.771 |
| Acyclic | 1,165 | 186.939 | 195.199 | 192.505 | 187.272 |
| Rotatable bonds ≥5 | 14,475 | 114.499 | 115.276 | 113.276 | 113.626 |
| Gap <4 eV | 1,892 | 118.415 | 117.399 | 113.364 | 116.213 |
| 4 ≤ gap <6 eV | 32,057 | 89.845 | 88.375 | 88.548 | 88.273 |
| Gap ≥6 eV | 16,051 | 123.465 | 124.240 | 122.150 | 123.370 |

Slice values are pass-60 MAE in meV. Rotatable bonds are single bonds between nonterminal atoms with at least one endpoint outside a ring.
