# Full-capacity Independent PPGN 100K paired screen

**POSITIVE_UNDER_CONTRACT for the mechanism, STOP for PPGN scale-up.** Channel-wise
matrix multiplication won both frozen gates a second time, and the effect roughly
doubled with capacity (−15.599 meV versus −8.036 meV at width 16). Full capacity
also cut 38.804 meV of absolute error. It is still 26.508 meV behind the aligned
100K GPT-T reference and it makes a 50/50 blend worse, so this is not a
competitive pure-2D backbone and it does not earn a 500K or wider allocation.

## Acceptance

Kaggle1 kernel `nothingnessvoid/molgap-ppgn-fullcap-100k-20261202-s42`, version 1,
kernel id 148971834, completed on **one** Tesla T4. The accelerator SKU was
`NvidiaTeslaT4` (the two-GPU SKU is `NvidiaTeslaT4x2`), both arm summaries report
`Tesla T4` with peak allocation 981 MiB on a single device, and the arms ran
sequentially inside one 6,199.3 s session (3,358.5 s + 2,798.9 s + 29.4 s startup).
The 2×T4 preflight alternative was not used.

All 136 downloaded files match the [retrieval manifest](evidence/retrieval.json).
Both arms reached 60/60 passes and their traces agree across Kaggle stdout, the
per-arm JSONL, the summaries and the terminal checkpoints. Every one of the 120
published per-pass prediction arrays is finite, has 50,000 rows, carries exact
ordered dev indices 500,000–549,999 and reproduces its logged dev MAE to at most
6.2e-5 meV (the arrays are T4 FP32, the recomputation is CPU float64). The ordered
targets come from the hash-verified aligned 100K GPT-T probe artifact, which the
prior screen already proved row- and label-identical to the fixed dev shard.

| Arm | Parameters | Mean s/pass | Total walltime | Pass-60 dev MAE | Best dev MAE (pass) |
|---|---:|---:|---:|---:|---:|
| `ppgn_matmul_fullcap` | 2,252,033 | 55.9754 | 3,358.524402 s / 0.9329 h | **182.597590 meV** | **182.445746 meV (58)** |
| `separable_rowcol_fullcap` | 2,252,033 | 46.6484 | 2,798.902084 s / 0.7775 h | 198.196616 meV | 198.194226 meV (59) |

Parameter counts are identical, not merely within 5%: both arms hold 2,252,033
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

Every comparison below uses rows 500,000–549,999 and the same targets. The
aligned 100K GPT-T reference scores **156.089581 meV**; the local `125–130 meV`
range in the task brief is not supported by any local record, and the canonical
156.627 meV is on rows 100,000–149,999 rather than this cohort. The protocol's
"134–140 meV strong-backbone tier" also has no verifiable local artifact — the
nearest bounded references are 141.374 meV (frozen K1-v4 distillation, other
cohort) and 150.981 meV (100K GPT-T pair_update_norm, this cohort). Both are
treated as unverified context.

| Reference | Reference MAE (meV) | Full-cap PPGN (meV) | Deficit (meV) | Signed-residual `r` | 50/50 blend (meV) | Blend vs reference (meV) |
|---|---:|---:|---:|---:|---:|---:|
| GPT-T (aligned) | 156.089581 | 182.597590 | +26.508009 | 0.721606 | 157.822071 | +1.732490 |
| GPT-T pair_update_norm | 150.980936 | 182.597590 | +31.616654 | 0.727328 | 154.688741 | +3.707805 |
| PPGN lightweight 100K | 221.401470 | 182.597590 | −38.803880 | 0.781953 | 189.083392 | +6.485802 |

Using each arm's best checkpoint moves these by under 0.1 meV (`r = 0.721906` and
`0.726998`). DeMol stays unavailable: no verified 100K-trained DeMol predictions
exist on rows 500,000–549,999, and the prior exhaustive 266-candidate search is
recorded in the [width-16 residual evidence](../pcqm_ppgn_100k_20261201/evidence/residuals.json).
[Reference provenance and residual evidence](evidence/residuals.json)

## Scientific verdict

`POSITIVE_UNDER_CONTRACT` on the mechanism, `STOP` on the architecture.

The mechanism result is now strong: the same sign, a wider interval-free margin at
equal walltime, and a magnitude that grew from −8.036 meV to −15.599 meV when
capacity went from 17,633 to 2,252,033 parameters. That is real evidence that
aligned channel contraction beats marginal row/column pooling, and it is the
second independent confirmation.

The architecture result is not competitive. Capacity bought 38.804 meV (17.53%
relative) but closed only 59.41% of the 65.312 meV aligned GPT-T gap. Two features
of the remaining 26.508 meV deficit matter more than its size:

- The blend is still harmful. At width 16 the GPT-T blend lost 14.806 meV; here it
  loses 1.732 meV. The full-capacity errors are correlated enough with GPT-T
  (`r = 0.7216`) that equal weighting cannot add information, and the blend is
  still worse than GPT-T alone. Full capacity narrowed the damage without turning
  the ensemble additive.
- The deficit did not shrink with capacity the way a sample-efficiency gap does.
  At the best epoch (pass 58) fresh-parameter train MAE is 140.550 meV against a
  182.446 meV dev EMA — a 41.897 meV generalization lag — and the last third of the
  schedule is flat (dev 182.740 / 182.658 / 182.486 / 182.446 / 182.478 / 182.598
  for passes 55–60) while train MAE keeps creeping down to 139.970 meV by pass 60.
  More parameters at 100K are spending capacity on train fit, not on transferable
  structure.

Consequently PPGN is not close enough to the 100K frontier to justify 500K or
wider. A 500K run at this architecture would spend roughly an order of magnitude
more T4 time to test a model that trails a 5.25M-parameter GPT-T by 26.5 meV and
still does not help an ensemble. The honest budget decision is
`stop_100k_ppgn_scale_up`; the useful residue is the mechanism finding, which is
family-agnostic and already reusable.

If PPGN is ever revisited, the discriminators that would matter are the
generalization lag and the blend behaviour, not more width. Nothing here tests
the mechanism at 500K, so the mechanism claim stays scoped to 100K.
