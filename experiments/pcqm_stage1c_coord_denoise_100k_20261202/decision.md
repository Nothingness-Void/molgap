# Stage 1C coordinate denoising decision

**NEGATIVE_UNDER_CONTRACT. STOP Stage 1C: coordinate position denoising did not improve pure-2D gap MAE over matched clean joint 2D/3D training.**
At pass 60 the denoising arm is 0.795 meV worse than the control (95% CI −0.093 to +1.660), so the interval does not support a gain.
The protocol needs a strictly negative upper bound, so the hypothesis is not supported.

## Acceptance

Kaggle2 kernel `kaseichou/molgap-stage1c-coord-denoise-t4x2-100k-20261202s42` version 1 ended COMPLETE on two Tesla T4 GPUs
(control on GPU 0, denoising on GPU 1, FP32, batch 256). Both arms ran 60 of 60 passes, share one Kaggle initialization digest
(`1a8ffc45a3a24d22d94c35ff0593854c8a4307a451520773d6d0da8e47324966`), one batch membership digest and an identical per-pass modality sequence.
Each wrote 50,000 finite pure-2D dev predictions. The dev shard hash matched and its source rows are exactly 500,000..549,999.
Stored predictions give the same MAE as the training logs. Our own 10,000-draw bootstrap (seed 42) matched the kernel `decision.json` to the last digit
(same random stream, so a recomputation, not a new draw). The Kaggle digest differs from the local smoke digest (`b6e020fc…`); the comparison is unaffected because both arms share the Kaggle one.
The `finite_gradients_all_updates` and `pure_2d_reload_bitwise` fields read false in the full-run summaries because they are smoke-only fields; the smoke gate passed before release.
[Verified evidence](evidence/verified_evidence.json) · [Kernel decision](evidence/kernel_decision.json) · [Retrieval hashes](evidence/kernel_retrieval.json)
Retrieval used the unbound kernel route, so no run-keyed acceptance record exists. This is a single-seed development result.
Tail holdout, official valid and test were not read.

## Results

| Arm | Pass-60 MAE (meV) | Best MAE (meV, pass) | Coord MSE pass 1 → 60 | s/pass (train) | Arm wall (s) |
|---|---:|---:|---:|---:|---:|
| p1_joint_control | 148.613 | 147.957 (47) | n/a | 71.12 (59.05) | 4,267 |
| coord_pos_denoise_joint | 149.409 | 149.409 (60) | 0.932 → 0.907 | 73.60 (61.20) | 4,416 |

The kernel ran both arms in parallel: 4,590 s (1.275 h) end to end. Denoising adds 3.5% to pass time. Aligned Stage 1A pure-2D scratch: 150.397 (pass 60) / 149.806 (best) meV.

| Paired difference (pass 60 unless noted) | Delta (meV) | 95% CI (meV) |
|---|---:|---:|
| denoise − control | +0.795 | [−0.093, +1.660] |
| denoise − control (best-dev) | +1.452 | [+0.583, +2.306] |
| denoise − Stage 1A scratch | −0.988 | [−1.904, −0.089] |
| control − Stage 1A scratch | −1.784 | [−2.654, −0.905] |

## Reading

The denoising head barely learned. The coordinate loss is measured against unit-variance normalized noise, so 1.0 is the zero-prediction level.
It only fell from 0.932 to 0.907 over 60 passes (a 2.7% drop) and it was still above 0.90 at the end. With so little signal the 0.05-weighted term acts as noise on the gap objective.
The joint-training control, with clean coordinates and the same 2D/3D mix, already beats scratch by 1.8 meV, so the small gain over scratch is explained by the matched joint training and not by denoising.
The denoising arm gives back 0.8 meV of that, and its best-dev pass is the last one, so it was still improving slowly, but the control's best (147.957) is 1.5 meV better.
Prediction bias hints at the same effect: mean signed error is +4.1 meV for control, +7.5 meV for denoising and −2.2 meV for scratch.
By gap, denoising helps below 4 eV (−3.3 meV on 1,892 rows), is neutral at 4-6 eV (+0.03 on 32K rows) and hurts at 6 eV and above (+2.8 on 16K rows).
For 3D-sensitive slices, acyclic molecules lose most (+6.3 meV on 1,165 rows) and molecules with 3 or more rotatable bonds lose +1.3 meV, while rows with under 3 rotatable bonds gain 0.5 meV. We expected the opposite: if denoising taught geometry, flexible molecules should gain.
Control and denoising errors are highly shared (correlation 0.86), so the arms differ by small shifts.
The control-error bands split rows by control error, so they carry a regression-to-mean bias: they show +16.0 meV on 37.5K rows under 200 meV and −45.0 meV on 12.5K rows at or above 200 meV, which is mostly that bias and not evidence.

## Next

Do not extend Stage 1C on these results. A later denoising test needs a position head that first shows a coordinate loss clearly below the zero-prediction level, and a second seed.
