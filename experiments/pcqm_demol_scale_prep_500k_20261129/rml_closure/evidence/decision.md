# No-go for DeMol batch-256 FP16 alignment

Retain the frozen [batch-128 FP32 DropPath baseline](../pcqm_demol_droppath_fast_500k_20261127/decision.md). The uncapped-ring/RMS candidate missed both preregistered development thresholds. Close the legacy control as `CLOSED` and the candidate as `NEGATIVE_UNDER_CONTRACT` for development alignment. Neither arm qualifies for strict replay through the stock verifier.

## Kaggle2 T4 benchmark

On the 4,096-row benchmark sample, each case used 30 warmup and 250 timed updates. All four had zero nonfinite losses or gradients. [Benchmark summary](audit_v2/evidence/bench_summary.json)

| Case | Molecules/s | Update p50 / p95 (ms) | Peak allocated VRAM (MB) |
| --- | ---: | ---: | ---: |
| Legacy, batch 128 FP32 | 664.70 | 191.33 / 207.67 | 655.76 |
| Fixed, batch 128 FP32 | 663.66 | 191.75 / 205.73 | 649.71 |
| Fixed, batch 256 FP16 | 1,124.51 | 226.79 / 240.64 | 895.44 |
| Fixed, batch 512 FP16 | 2,062.24 | 247.34 / 271.26 | 1,596.65 |

Batch 256 FP16 achieved 1.69× legacy throughput in the benchmark. Uncapped enumeration retained every expected ring in all nine probes, including 1/1 versus 0/1 on the 32-atom ring and 19/19 versus 16/19 on the 90-heavy-atom graph. The RMS probe at 20, 80 and 90 atoms had a max/min pre-LayerNorm norm ratio of 1.00000012 and finite FP16 gradients.

## Kaggle1 500K development

Both arms completed 60 passes, 117,180 optimizer steps and 29,998,080 sample presentations. Values below use the primary EMA trace and are in meV. The [protocol](protocol.md) sets ceilings of 97.928322 at best and 98.532057 at pass 60.

| Arm | Best (pass) | Pass 60 | Best Δ vs historical | Pass-60 Δ vs historical | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Historical `droppath010` | 97.428322 (50) | 98.032057 | — | — | Reference |
| `legacy_b256_fp16` | 98.159902 (55) | 98.387390 | +0.731580 | +0.355333 | Best fails, pass 60 passes |
| `fixed_b256_fp16` | 98.468348 (43) | 98.992229 | +1.040026 | +0.960172 | Both fail |

On the same 50,000 internal-development rows, the selected-checkpoint paired difference (fixed minus legacy) was **+0.308436 meV**, 95% CI **[−0.200228, +0.789134]** (2,000 row-bootstrap draws, seed 42). Pass-60 trace MAEs differ by **+0.604838 meV**. Pass-60 predictions were absent from the retained outputs, so the interval applies to selected checkpoints only. The historical selected predictions also pair by identical rows and targets. The legacy change versus historical is +0.731590 meV [0.264179, 1.212410] from those saved vectors. [Same-run analysis](audit_v2/evidence/paired_selected.json) · [Historical analysis](audit_v2/evidence/paired_historical_best.json)

The legacy control puts +0.732 meV of the best-endpoint regression and +0.355 meV of the pass-60 regression in the shared training change from batch 128 FP32 to batch 256 FP16, including its coupled update cadence, LR and EMA changes. This historical comparison cannot isolate precision from batch size or the schedule. The concurrent pair puts an additional +0.309 meV best and +0.605 meV at pass 60 on the bundled ring/readout change. The selected-checkpoint interval spans zero, and the design does not separate ring enumeration from RMS readout. The large-molecule probes establish ring retention and norm stability in the benchmark. They do not establish a development MAE gain.

## Post-training failure and retention

The worker logs for [legacy](audit_v2/legacy_b256_fp16/evidence/train.log) and [fixed](audit_v2/fixed_b256_fp16/evidence/train.log) report `Runtime precision mismatch`. At producer commit `f90eb056231803f711c61ff4fb8a24edd0521623`, `family_training_outputs.inspect_session_output` called `_runtime(manifest["runtime"], context, "fp32")` after publishing a manifest whose precision matched the frozen FP16 recipe. Both train workers exited 1 after completing training and exporting checkpoints. The pair wrapper summarized those exits as `Arm failed during train`; Kaggle reported ERROR.

Version-pinned retrieval hash-verified both manifests, native proof bundles and execution retention. Strict and non-strict `accept_run.py --diagnose` reproduced the precision error. An independent CPU audit reran the remaining session inspection with the recipe precision and the launch's pinned target-encoding plan. Both arms passed SHA-256, checkpoint, prediction and trace checks, including all 60 passes, matching selected-model/trace/prediction metrics and the final resume checkpoint. The archived records use the RML legacy terminal path and preserve the stock verifier block. [CPU audit](audit_v2/evidence/inspection.json) · [Execution report](audit_v2/evidence/execution_report.json)

The allocation ledger measures 26.466272 T4-hours over both segments within the observed Python runtime windows. Tail holdout was skipped under the protocol's training and internal-development-only authority.
