# Decision — DeMol-CIN uniform stochastic depth at 500K

Close Kaggle3 run `pcqm-demol-droppath-fast-500k-20261127-s42` (attempt `v1`). The reference, `no_droppath`, is **CLOSED**. The candidate, `droppath010`, is **POSITIVE_BELOW_GATE**. Both arms completed the frozen seed-42 FP32 protocol.

## Development

All MAEs and give-back values are in meV. Best means the checkpoint selected on internal development for that EMA decay.

| Arm | EMA 0.999 pass 60 | EMA 0.999 best (pass) | EMA 0.999 give-back | EMA 0.9999 pass 60 | EMA 0.9999 best (pass) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_droppath` | 99.687405 | 97.931698 (47) | 1.755707 | 99.460714 | 97.463317 (45) |
| `droppath010` | 98.032057 | 97.428322 (50) | 0.603735 | 97.887687 | 97.357549 (52) |

The native EMA 0.999 pass-60 delta (candidate minus control) is **−1.655348 meV**. The reported paired 95% CI was **[−2.252369, −1.102857] meV** over 2,000 row-bootstrap draws. A recomputation from the retained offline pass-60 predictions on 50,000 development rows gave −1.655318 meV and [−2.252361, −1.102849] meV.

Two of three preregistered clauses passed. The CI upper bound was below zero and candidate give-back was below 1.0 meV. The pass-60 delta failed the ≤ −3.0 meV clause. The gain was 0.265× the [100K controlled result](../pcqm_demol_droppath_100k_20261125/closure_v1/decision.md), supporting scale attenuation as the observed failure mode. The [standard closure summary](closure_v1/measured_pcqm-demol-droppath-fast-500k-20261127-s42.json) measures the development-selected checkpoints.

## Three-segment continuity

| Arm | Kaggle version 1 pause (passes / updates) | Version 2 pause (passes / updates) | Version 3 finish (passes / updates) | Total process wall |
| --- | ---: | ---: | ---: | ---: |
| `no_droppath` | 28 / 112,355 | 53 / 210,129 | 60/60 / 234,360 | 73,281 s |
| `droppath010` | 27 / 109,251 | 52 / 203,112 | 60/60 / 234,360 | 75,115 s |

The v2 and v3 submissions pin their immediate predecessors. At each transition, the validated resume bundle binds the paused checkpoint, optimizer and sampler cursor, and the continued trace preserves the prior trace as an exact prefix. Both v3 actual-resume certificates match the v2 paused checkpoint SHA-256 and optimizer step. Each arm finished with 29,998,080 sample presentations. Process wall is cumulative across the three segments.

The stock strict closeout compared the v3 journal's v2 predecessor SHA-256 with the v1 receipt. RML closure uses the retained receipts, verified resume chain, and mechanical terminal evidence. Strict replay qualification remains unavailable through that check.

## Offline tail_holdout_v1

The same 128,606 rows were scored for all four checkpoints. Deltas are candidate minus control, with paired 95% CIs in meV. Ranks use the retained 500K leaderboard augmented with these four scores.

| Checkpoint | `no_droppath` MAE (meV) | `droppath010` MAE (meV) | `droppath010` rank | Delta and 95% CI (meV) |
| --- | ---: | ---: | ---: | --- |
| Pass 60 | 106.433891 | 103.303671 | #1 | −3.130227 [−3.561778, −2.688027] |
| Development best | 104.732350 | 103.634007 | #2 | −1.098346 [−1.475434, −0.691795] |

For the two-expert analysis, `droppath010_best` (103.634 meV) and `gptrans_500k_init_s44` (107.273 meV) had signed-residual Pearson correlation 0.831975. A 40/60 GPTrans/DeMol blend reached 100.465 meV and a 50/50 blend reached 100.676 meV. These offline observations leave the preregistered development outcome in force.
