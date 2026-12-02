# Full-capacity Independent PPGN 100K paired screen

**POSITIVE_UNDER_CONTRACT for the mechanism, STOP for PPGN scale-up.** Channel-wise
matrix multiplication improved on the separable control at pass 60 and at
matched walltime. The pass-60 effect grew from −8.036 meV at width 16 to
−15.599 meV, and the full-capacity PPGN improved its pass-60 MAE by 38.804 meV.
It still trails the aligned 100K GPT-T reference by 26.508 meV and worsens the
preregistered 50/50 blend by 1.732 meV. Stop at 100K.

## Acceptance

Kaggle1 kernel `nothingnessvoid/molgap-ppgn-fullcap-100k-20261202-s42`, version 1,
kernel id 148971834, completed on one Tesla T4 (`NvidiaTeslaT4`) from source
`31ef29639`. The sequential matmul and separable arms peaked at 981.025 and
855.295 MiB, respectively. The Kaggle log spans 6,199.296 s (1.722027 wall-h).
Arm timers sum to 6,157.426 s (1.710396 elapsed h), leaving 41.870 s outside the
arm timers, including 29.378 s before `data_ready`. Allocated T4-hours are
unmeasured. [Kaggle submission receipt](evidence/submission_receipt.json)

All 136 downloaded files match the [retrieval manifest](evidence/retrieval.json).
Both arms reached 60/60 passes and their traces agree across Kaggle stdout, the
per-arm JSONL, the summaries and the terminal checkpoints. Every one of the 120
published per-pass prediction arrays is finite, has 50,000 rows, carries exact
ordered dev indices 500,000–549,999 and reproduces its logged dev MAE to at most
6.2e-5 meV (T4 FP32 predictions, CPU float64 rescore). The verifier checked the
aligned GPT-T probe's NPZ SHA-256 and confirmed that its ordered indices and all
50,000 labels exactly match the pinned fixed-500K development shard.

| Arm | Parameters | Mean s/pass | Total walltime | Pass-60 dev MAE | Best dev MAE (pass) |
|---|---:|---:|---:|---:|---:|
| `ppgn_matmul_fullcap` | 2,252,033 | 55.9754 | 3,358.524402 s / 0.9329 h | **182.597590 meV** | **182.445746 meV (58)** |
| `separable_rowcol_fullcap` | 2,252,033 | 46.6484 | 2,798.902084 s / 0.7775 h | 198.196616 meV | 198.194226 meV (59) |

Both arms hold exactly 2,252,033
trainable parameters (`sum(p.numel())`, stored in the checkpoint and the summary).
The saved state dicts hold 2,252,042 elements because of a 9-element non-trainable
`atom_offsets` buffer. Matmul costs 1.199944× the separable per-pass walltime.

| Comparison | Matmul MAE (meV) | Separable MAE (meV) | Matmul minus separable (meV) | Paired 95% CI (meV) |
|---|---:|---:|---:|---:|
| Pass 60 | 182.597590 | 198.196616 | **−15.599026** | [−16.800347, −14.447375] |
| Each arm's best dev (58 vs 59) | 182.445746 | 198.194226 | **−15.748480** | [−16.942091, −14.608292] |
| Equal walltime (50 vs 60) | 183.530163 | 198.196616 | **−14.666453** | [−15.823730, −13.512490] |

Endpoint intervals use 2,000 paired row resamples with `default_rng(42)`. Unlike
the width-16 screen, this run retained per-pass predictions for all 60 passes, so
the equal-walltime gate now carries a paired interval instead of a scalar point
estimate. At the separable arm's pass-60 cutoff of 2,798.902084 s, matmul last
completed pass 50 at 2,797.975512 s. [Paired evidence and full precision](evidence/paired.json)

## Cross-family residuals

Every comparison below uses development rows 500,000–549,999 and the same
targets. No verified result establishes the 125–130 meV range or the protocol's
historical 134–140 meV tier on this cohort. On development rows 100,000–149,999,
canonical 100K GPTrans-T V4 scored 156.627 meV and the selected 100K GPT-T
PairUpdateNorm control scored 139.440 meV, within the historical tier.
[Historical PairUpdateNorm decision](../pcqm_gptrans_hl_gauss_100k_20261118/decision.md)

| Reference | Reference MAE (meV) | Full-cap PPGN (meV) | Deficit (meV) | Signed-residual `r` | 50/50 blend (meV) | Blend vs reference (meV) |
|---|---:|---:|---:|---:|---:|---:|
| GPT-T (aligned) | 156.089581 | 182.597590 | +26.508009 | 0.721606 | 157.822071 | +1.732490 |
| GPT-T pair_update_norm | 150.980936 | 182.597590 | +31.616654 | 0.727328 | 154.688741 | +3.707805 |
| PPGN lightweight 100K | 221.401470 | 182.597590 | −38.803880 | 0.781953 | 189.083392 | −32.318078 |

The lightweight blend is 6.485802 meV worse than full-capacity PPGN alone.
Selecting the best full-capacity PPGN checkpoint lowers its MAE by 0.151844 meV.
With that checkpoint, the 50/50 blends remain +1.661993 meV versus GPT-T
and +3.637202 meV versus PairUpdateNorm. The width-16 and full-capacity scale
comparison uses CPU float64 rescoring for both models. The prior 266-candidate
search found no verified 100K-trained DeMol predictions on these rows.
[Width-16 residual evidence](../pcqm_ppgn_100k_20261201/evidence/residuals.json)
[Reference provenance and residual evidence](evidence/residuals.json)

## Scientific verdict

`POSITIVE_UNDER_CONTRACT` on the mechanism, `STOP` on the architecture.

Aligned channel contraction beat marginal row/column pooling at both tested
capacities (17,633 and 2,252,033 parameters per arm). Both screens used seed 42
and the same train and development rows. The bootstrap intervals quantify
development-row uncertainty for the observed pair.

The pass-60 architecture improvement closed 59.41% of the 65.312 meV gap to
aligned GPT-T. The preregistered 50/50 GPT-T blend still lost 1.732 meV, down from
14.806 meV in the width-16 screen. The result is specific to equal weighting.
At pass 58, live training MAE was 140.550 meV and EMA development MAE was
182.446 meV, a 41.896 meV difference between those metrics. EMA development MAE
improved from 190.442 meV at pass 40 and ranged from 182.446 to 182.740 meV over
passes 55–60. Those measurements describe the observed fit and leave its cause
unresolved.

The aligned GPT-T deficit and the 50/50 result support
`stop_100k_ppgn_scale_up`. The mechanism finding applies to this 100K contract.
The historical-tier comparison carries `comparator_missing` because the tier
has no verified score on these exact rows.
