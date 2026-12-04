# Full-scale SSWL-x (10.86M, BF16 B512) on IMS

**STOP · NEGATIVE_UNDER_CONTRACT (`permanent_stop: true`).** Freed from the 500K data bottleneck at 3.25M training rows, `sswl_x` scored **92.562 meV** standalone on `tail_holdout_v1` (rows `3,250,000..3,378,605`, 128,606 molecules), failing the preregistered `<= 88.50 meV` standalone gate (+6.619 meV behind full-scale DeMol `85.944 meV`, +4.624 meV behind the 4-seed GPT-T mean `87.938 meV`). Adding `sswl_x` as an equal-weight 7th member moved the 6-member incumbent (`82.746 meV`) to **82.731 meV** (**−0.015 meV**, 95% paired bootstrap CI `[−0.067, +0.037] meV`), failing both the `<= −0.50 meV` primary gate and the `CI upper < 0` gate. The 3-family equal blend `(GPT-T s42 + DeMol s42 + SSWL-x s42) / 3` regressed from `83.932 meV` to **84.028 meV** (**+0.096 meV**, 95% CI `[−0.035, +0.220] meV`).

| Metric (`tail_holdout_v1`, 128,606 rows) | Value | Preregistered Gate | Result |
|---|---:|---:|---|
| `sswl_x` standalone pass-60 primary EMA | **92.562 meV** | `<= 88.50 meV` | FAIL |
| 6-member incumbent `(4 GPT-T + DeMol + S1 P1)` | 82.746 meV | reference | verified |
| 7-member equal blend `(+ SSWL-x)` | **82.731 meV** | — | — |
| 7-member minus 6-member [95% CI] | **−0.015 [−0.067, +0.037] meV** | `<= −0.50` & `CI_hi < 0` | FAIL |
| 2-family `(GPT-T s42 + DeMol s42)` | 83.932 meV | reference | verified |
| 3-family `(+ SSWL-x s42)` | **84.028 meV** | — | — |
| 3-family minus 2-family [95% CI] | **+0.096 [−0.035, +0.220] meV** | descriptive | regressed |
| Signed-residual Pearson `r` vs `GPT-T s42` / `DeMol s42` | `0.8701` / `0.8667` | descriptive | mild decorr |

IMS job `2317342.ccpbs1` (`NVIDIA A100-SXM4-80GB`, BF16 autocast + TF32, physical batch 512, 60 passes = 380,820 steps, seed 42) completed in a single segment in **24,332.7 s (6.759 A100-hours)** against the 50 A100-hour cap, with flat host RSS (`3.35 GB` vs 15 GB limit), peak VRAM `5.38 GB`, and final pass-60 train MAE `74.48 meV`. All seven required outputs matched worker SHA-256 digests on retrieval (`D:\molgap-artifacts\retrieved\pcqm-sswl-x-full-bf16-ims-20261204-s42`). One offline local FP32 pass (TF32 disabled, RTX 5060) scored `tail_holdout_v1` with zero access to `official_valid`, `test_dev`, or `test_challenge`; bootstrap used 2,000 paired row resamples (`default_rng(42)`). Evidence lives in [tail_eval.json](evidence/tail_eval.json) and [run_provenance.json](evidence/run_provenance.json); failure-mode attribution lives in [attribution.md](attribution.md). Pure-2D full-scale SSWL is permanently closed with no second seed or follow-up released.
