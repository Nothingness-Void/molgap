# SSWL capacity scale-up at 500K: decision

**STOP · NEGATIVE_UNDER_CONTRACT** (`sswl_m` primary verdict `STOP`, attribution `data_limited` supported; `sswl_x` secondary report `INCONCLUSIVE`). Under [protocol.md](protocol.md), `sswl_m` sets the closure-gate verdict and missed the 3.0 meV annealed capacity floor (`|E60| = 2.496 < 3.0` meV) while improving training fit by 8.59 meV over small SSWL.

| Arm (params) | M(40) (meV) | M(60) (meV) | Best dev (meV @ pass) | P60 Δ vs small SSWL [95% CI] (meV) | P60 Δ vs GPT-T (meV) | Eval train60 (meV) | Dev−train (meV) | Rules 1–4 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sswl_dual` cited (2.06M) | 121.047 | 115.335 | 115.335 @ 60 | — | +13.362 | 96.64 | 18.70 | ref |
| `sswl_m` (6.07M) | 117.323 | 112.838 | 112.712 @ 57 | −2.496 [−3.048, −1.917] | +10.866 | 88.049 | +24.790 | `below_floor` -> `visible` -> `behind` -> **STOP** |
| `sswl_m_hold` (6.07M) | 117.323 | 114.568 | 114.568 @ 60 | −4.135 [−4.659, −3.623] vs small hold | +12.595 | 100.829 | +13.739 | hold−base +1.729 |
| `sswl_x` (10.86M) | 112.592 | 109.581 | 109.495 @ 58 | −5.753 [−6.338, −5.133] | +7.609 | 80.904 | +28.678 | `partial` -> `visible` -> `near` -> **INCONCLUSIVE** |
| `sswl_x_hold` (10.86M) | 112.592 | 111.754 | 111.145 @ 43 | −6.949 [−7.471, −6.438] vs small hold | +9.781 | 93.397 | +18.356 | hold−base +2.172 |

**Execution & integrity.** Kaggle 3 ran across three dual-T4 slots (`-a`, `-b`, `-c`): `-a` and `-b` hit cgroup OOM kills (`exit -9`) traced to missing `torch.no_grad()` around `torch._foreach_lerp_` EMA updates (~506 MiB/pass leak). Graceful survivor continuation in `-b` completed `sswl_m` + `sswl_m_hold` and preserved `sswl_x` through pass 51 plus its pass-40 snapshot. Wrapping EMA in `torch.no_grad()` reduced worker RSS spread to 0.125 / 0.094 MiB (peak cgroup 7.38 / 30 GiB, `oom_kill = 0`), and `-c` completed `sswl_x` passes 52–60 (GPU 0) and `sswl_x_hold` passes 41–60 (GPU 1) with exits `[0, 0]`. All 160 prediction files and 6 EMA checkpoints reproduced logged MAEs within `<= 2.6e-6` eV.

**Descriptive 50:50 blends (dev rows `[500000, 550000)`):**
- `sswl_x` + GPT-T (101.972 meV): signed residual `r = 0.863`, blend **100.916 meV** (`−1.056 [−1.428, −0.721]` meV).
- `sswl_x` + DeMol (97.428 meV): signed residual `r = 0.860`, blend 98.801 meV (`+1.373 [+1.029, +1.710]` meV).
- `sswl_m` + GPT-T: `r = 0.833`, blend 101.888 meV (`−0.084 [−0.498, +0.297]` meV).

Verified outputs and bootstrap CIs live in [inspection_summary.json](evidence/inspection_summary.json); attribution lives in [attribution.md](attribution.md).
