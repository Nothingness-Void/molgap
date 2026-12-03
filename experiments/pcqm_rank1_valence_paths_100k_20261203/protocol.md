- Blueprint Rank #1, fixed 100K PCQM4Mv2 Gap (eV), seed 42. Train rows [0, 100000), development rows [500000, 550000).
- Pure 2D GPTrans degree/bond-local pair-update norm, FP32 with TF32 off, size-bucketed batch 256, normalized Gap L1, AdamW 0.001/0.05, clip 1.0, four-pass warmup then cosine to 0.000001, EMA 0.999, 60 passes.
- Frozen seed-42 backbone initialization SHA-256 `a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b`. Width 16, 8,387 added parameters in each path arm.
- Private path-asset dataset version 1 carries the compressed path cache and exact backbone state. Verify its contents by SHA-256 at startup.
- Type each path end by its outer bond, neighboring atom (SP/SP2, lone-pair proxy, aromaticity, ring membership) and half-weighted central bond for length three. Pool independently by path length.
- CPU gate requires reversal and relabeling errors below 1e-6, pairwise-distinct pooled arm features in at least 30 non-aromatic composition families and exact parameter parity.
- Smoke gate requires matched initialization, finite gradients on every update, falling train loss in every arm, peak reserved VRAM below 7.0 GB and projected dual-T4 walltime at most 4.5 h.
- Pass-60 EMA only. Report overall paired J−F, J−S and J−B0 MAE deltas and equal-weight non-aromatic four-cell macro deltas using 10,000 paired row bootstrap draws and percentile 95% CIs. Stratify macro draws within saturated × cyclic cells. Saturated means all bonds are single, cyclic means any ring atom, and non-aromatic means no aromatic atoms.
- Pass the scientific gate if both macro J−F and J−S are at most −3.0 meV and both 95% upper bounds are below zero. J−S measures path-endpoint pairing sensitivity.
- Planned allocation 2.6 h wall / 5.2 T4-device-hours. Admission ceiling 4.5 h wall by smoke projection.

| GPU | Arm order | Path interaction |
| --- | --- | --- |
| 0 | `F_endpoint_sq` | Mean same-endpoint squares across orientations |
| 0 | `S_cross_perm` | Uniform cross-pairing over distinct paths of the same length within each molecule |
| 1 | `B0_backbone` | Original backbone |
| 1 | `J_endpoint_prod` | Mean matched endpoint products across orientations |

- In S, singleton path groups retain the matched product. Empty path groups pool to zero.
