# PPGN and SSWL 500K pairs: decision

Rules applied exactly as in [protocol.md](protocol.md); no threshold changed; development rows 500,000-549,999
and the fixed pass-60 EMA only. Mechanical acceptance: [acceptance.md](acceptance.md). Raw labels:
[evidence/analyze.json](evidence/analyze.json) (output of `analyze.py`).

## Numbers (dev MAE, meV)

| Arm | M(40) | M(60) |
|---|---:|---:|
| `ppgn_matmul` | 167.440 | 154.637 |
| `ppgn_separable` | 164.773 | 154.485 |
| `ppgn_matmul_hold` | 167.440 (shared) | 166.492 |
| `sswl_dual` | 121.047 | 115.335 |
| `sswl_single` | 124.586 | 118.671 |
| `sswl_dual_hold` | 121.047 (shared) | 118.702 |

| Family | E (CI) | L (CI) | H (CI) | A | r to GPT-T 101.97 |
|---|---|---|---|---:|---:|
| PPGN | +0.152 (-0.569, +0.848) | 12.803 (12.372, 13.211) | 0.948 (0.596, 1.290) | 11.855 | 1.5165 |
| SSWL | -3.337 (-3.938, -2.739) | 5.713 (5.307, 6.133) | 2.345 (2.020, 2.687) | 3.368 | 1.1311 |

100K references (different scale, context only): PPGN matmul 182.60, SSWL dual 189.67 meV at pass 60;
pair effects -15.599 and -5.809 meV.

## Labels (mechanical)

| Family | Rule 1 | Rule 2 | Rule 3 | Rule 4 |
|---|---|---|---|---|
| PPGN | `gone` | `annealing_driven` | `falls_behind` | `STOP` |
| SSWL | `retained` | `mixed` | `keeps_pace` | `INCONCLUSIVE` |

## Decision

- **PPGN: STOP.** No scale-up. Outcome `NEGATIVE_UNDER_CONTRACT`.
- **SSWL: INCONCLUSIVE.** No scale-up and nothing released. Outcome `INCONCLUSIVE`. A second seed needs a person's
  authorization (protocol, "Rejected").

## Attribution

PPGN: failure_mode `lost_at_scale`. The 100K pair effect (-15.6 meV) is not detectable at 500K (CI contains 0),
and the held-LR branch is 11.9 meV worse than annealing. Why the matmul effect vanished is not established by this
run: `insufficient_evidence` for any mechanism claim.
SSWL: failure_mode null (the enum has no fitting value; `insufficient_evidence`). The effect is
retained but the held-LR test lands in `mixed`.

Single seed; the bootstrap measures dev-row sampling only. No tail set, official valid or test was used.
