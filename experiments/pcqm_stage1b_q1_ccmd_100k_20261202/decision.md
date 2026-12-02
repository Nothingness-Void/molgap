# Stage 1B Q1-gated CCMD decision

**NEGATIVE_UNDER_CONTRACT. STOP the Q1 gate: it beats scratch and random 15%, but not uniform transfer.**
The protocol needs a negative upper bound against all three controls. Q1 minus uniform is +0.428 meV (95% CI −0.430 to +1.279), so Q1 is not supported.
Uniform all-layer CCMD does beat scratch (−4.081 meV), but it only ties the Stage 1A pure-2D teacher arm in absolute MAE (−0.530 meV, CI −1.407 to +0.341), and gains less than that arm did against its own scratch (4.1 vs 6.6 meV).
This run cannot tell 3D content apart from the 500K-row teacher.

## Acceptance

Kaggle1 kernel `nothingnessvoid/molgap-stage1b-q1-ccmd-t4x2-100k-20261202-s42` version 1 ended COMPLETE on two Tesla T4 GPUs.
All four arms ran 60 of 60 passes at batch size 256 in FP32. All four share one initialization digest
(`e8151a69c98423fc8cf9fdee32d531e5163f6273b3fa659fcb3c1408d9480330`). Each wrote 50,000 finite pure-2D dev predictions.
The dev shard hash matched the pinned value and its source rows are exactly 500,000..549,999.
Stored predictions give the same MAE as the training logs. Our 10,000-draw bootstrap (seed 42) recomputed the kernel's four `decision.json` comparisons to the last digit
(same random stream, so a recomputation, not a new draw). The two extra pairs (random vs scratch, uniform vs random) are new.
[Verified evidence](evidence/verified_evidence.json) · [Kernel decision](evidence/kernel_decision.json) · [Retrieval hashes](evidence/kernel_retrieval.json)
Retrieval used the unbound kernel route, so no run-keyed acceptance record exists. This is a single-seed development result.
Tail holdout, official valid and test were not read. The `finite_gradients` and `head_free_reload` flags in the kernel summaries are `false` because they are smoke-only checks; the local smoke passed them before release.

## Results

| Arm | Pass-60 MAE (meV) | Best MAE (meV, pass) | s/pass (train) | Arm wall (s) |
|---|---:|---:|---:|---:|
| scratch | 147.299 | 146.707 (45) | 75.89 (62.94) | 4,554 |
| uniform_3d_ccmd | 143.218 | 142.910 (48) | 77.86 (64.86) | 4,672 |
| q1_gated_3d_ccmd | 143.646 | 143.416 (45) | 76.66 (63.75) | 4,599 |
| random_15pct_3d_ccmd | 145.709 | 144.498 (39) | 76.91 (63.97) | 4,615 |

Each GPU ran two arms in series. The kernel log ends at 9,445 s (2.62 h). The auxiliary loss adds 1.3% (Q1), 1.6% (random) and 3.0% (uniform) to pass time.

| Paired difference (pass 60) | Delta (meV) | 95% CI (meV) |
|---|---:|---:|
| uniform − scratch | −4.081 | [−4.958, −3.189] |
| Q1 − scratch | −3.653 | [−4.523, −2.738] |
| random 15% − scratch | −1.590 | [−2.446, −0.702] |
| Q1 − uniform | +0.428 | [−0.430, +1.279] |
| Q1 − random 15% | −2.063 | [−2.875, −1.233] |
| uniform − random 15% | −2.492 | [−3.331, −1.660] |

Against Stage 1A on the same 50,000 dev rows (different kernel, so these are not same-run pairs):
`teacher_2d_cos` 143.748 meV, `real_3d_cos` 147.242 meV, Stage 1A scratch 150.397 meV.

| Paired difference vs Stage 1A | Delta (meV) | 95% CI (meV) |
|---|---:|---:|
| uniform CCMD − teacher_2d_cos | −0.530 | [−1.407, +0.341] |
| Q1 CCMD − teacher_2d_cos | −0.102 | [−1.007, +0.797] |
| uniform CCMD − real_3d_cos | −4.024 | [−4.904, −3.141] |
| Stage 1B scratch − Stage 1A scratch | −3.098 | [−4.004, −2.228] |

## Reading

**Selection.** Q1 keeps 90% of the uniform gain on 15% of the rows (−3.65 vs −4.08 meV) and is 2.06 meV better than random 15%. So the gate picks better rows than chance.
It does not beat giving every row the loss, so there is no case for gating at this scale.

**Teacher data is not ruled out.** The frozen P1 teacher saw 500K rows, including every student row. Uniform CCMD ties the Stage 1A 2D-teacher arm in absolute MAE, but is weaker against each run's own scratch.
Stage 1A also showed that shuffled targets gain 1.9 meV and the 2D teacher gains 6.6 meV, so a large share of any gain is teacher or regularization, not 3D.
This run has no pure-2D CCMD arm from the same teacher, so the 3D part of the uniform and Q1 gains is unmeasured.
Q1's selection value (vs random) is the only effect here that separates a choice from the teacher.

**Scratch gap.** Stage 1B and Stage 1A scratch share the same initialization digest, clip norm and per-pass shuffle seed, yet differ by 3.1 meV (CI excludes zero).
The two kernels ran different code and different hardware pairing, and the cause is not isolated. A 3.1 meV gap is as large as the CCMD gains, so cross-kernel absolute comparisons are weak.
Within-kernel pairs are valid, but single-seed gains of 3–4 meV sit inside this unexplained spread.
Against its own scratch, the 2D teacher gained 6.6 meV in Stage 1A, versus 4.1 meV for uniform CCMD here. On that relative view uniform CCMD is about 2.6 meV weaker than the 2D teacher, not tied.
The absolute tie (−0.53 meV) and the relative gap point opposite ways, so the data do not show that uniform CCMD matches the 2D teacher.

**Gate scores are in-sample.** Q1 ranks rows by the teacher's 2D minus 3D error on rows the teacher trained on. Q1 beating random 15% shows that picking rows helps, not that 3D content helps.

**Slices** (50K dev rows; slice CIs are 2,000-draw, unadjusted and post hoc; structure uses topology only, rotatable bonds are single bonds between non-terminal atoms, excluding bonds with both ends in rings).

| Slice (n) | scratch | uniform | Q1 | random | 2D teacher (1A) | Q1 − scratch (CI) |
|---|---:|---:|---:|---:|---:|---|
| gap < 4 (1,892) | 276.2 | 272.8 | 298.3 | 283.0 | 268.3 | +22.1 [+13.1, +30.4] |
| gap 4–6 (32,057) | 133.9 | 128.3 | 130.4 | 130.6 | 127.0 | −3.5 [−4.6, −2.5] |
| gap ≥ 6 (16,051) | 158.9 | 157.8 | 151.8 | 159.7 | 162.5 | −7.0 [−8.6, −5.5] |
| acyclic (1,165) | 206.9 | 216.9 | 220.4 | 222.4 | 208.9 | +13.5 [+6.1, +21.1] |
| non-aromatic (12,712) | 197.5 | 198.2 | 194.1 | 199.4 | 197.9 | −3.4 [−5.6, −1.3] |
| rotatable ≥ 5 (14,475) | 146.5 | 145.5 | 144.0 | 146.9 | 145.7 | −2.5 [−4.1, −0.9] |
| ring ≥ 7 (1,047) | 216.1 | 207.6 | 209.6 | 213.0 | 217.2 | −6.5 [−13.9, +1.7] |

Q1's gain sits in gap ≥ 6 eV (−7.0 meV, where uniform and random gain nothing) and in flexible or non-aromatic molecules.
It loses on gap < 4 eV and on acyclic molecules (+22 and +13 meV). All CCMD arms hurt acyclic molecules (+10 to +16 meV), so that loss is not specific to the gate.
The gap < 4 eV loss is mostly Q1's (+22 meV; random +7 with a CI that crosses zero; uniform −3). Slices are descriptive only; none was pre-registered.

## Next

Do not advance the Q1 gate on these results. A later test needs a pure-2D CCMD arm from the same 500K teacher and a second seed.
Keep the gap ≥ 6 eV and flexible-molecule gain as a hypothesis, not a finding.
