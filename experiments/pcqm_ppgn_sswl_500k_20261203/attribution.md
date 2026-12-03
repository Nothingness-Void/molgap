# Attribution: PPGN and SSWL 500K pairs

Status: agent interpretation of closed evidence (weak). [decision.md](decision.md) is unchanged and owns the verdicts.
Rules: [protocol.md](protocol.md), "Preregistered readout". Numbers: [evidence/analyze.json](evidence/analyze.json).
Dev rows 500,000-549,999 and the fixed pass-60 EMA only. One seed. No tail_holdout_v1, official valid or test row was read.

## Mechanical labels and the rule behind each

| Family | Rule 1 (pair effect) | Rule 2 (LR) | Rule 3 (vs GPT-T) | Rule 4 | Why |
|---|---|---|---|---|---|
| PPGN | `gone` | `annealing_driven` | `falls_behind` | `STOP` | E +0.152 meV, CI (-0.569, +0.848) contains 0; H 0.948 < 1 meV, A 11.855 >= 0.5 L (L 12.803); r 1.5165 > 1.170 |
| SSWL | `retained` | `mixed` | `keeps_pace` | `INCONCLUSIVE` | E -3.337 meV, CI wholly below 0 and 3.0 <= abs(E) < 5.809; H 2.345 is positive but below T_H 3.0; r 1.1311 <= 1.215 |

Truth table rows used: `gone` -> `STOP`; `retained` + `mixed` -> `INCONCLUSIVE` (`mixed` never scales).

## What the evidence supports

- PPGN: the 100K pair effect (-15.6 meV) is not detectable at 500K. The held-LR branch is 11.9 meV worse than annealing
  (166.49 vs 154.64 meV), so the late fall in the curve is LR annealing, not unfinished optimization.
  Closure fact: `failure_mode = lost_at_scale`.
- SSWL: the dual-vs-single effect is kept at 500K (about 3.3 meV, 5.8 meV at 100K). The held-LR branch is 3.4 meV worse than
  annealing (118.70 vs 115.34 meV), but H is under the 3.0 meV threshold, so the LR question has no clean answer.
  Closure fact: `failure_mode = null` (no enum value fits).

## Not identifiable from this run (`insufficient_evidence`)

- Why the PPGN matmul effect vanished at 5x rows (data scale, optimization budget, or architecture): no run varies one factor.
- Whether the SSWL effect of about 3.3 meV is above training noise: one seed. The nearest noise evidence is other models
  (500K GPT-T init-noise SD 0.520 meV), so it is context only.
- SSWL power: `L_100K` is 3.3 meV and `T_H` 3.0 meV, so a real small LR effect can land in `mixed` by design (protocol).
- Both candidates trail the 60-pass GPT-T 500K reference (101.97 meV) at the same passes; this is context, not a paired test.

## Cheapest falsifier

SSWL only: a second seed of `sswl_dual` and `sswl_single` (and the hold branch), if a person authorizes it. It would separate a
real 3 meV pair effect from init noise. PPGN has no open question at this scale.

The 100K attribution notes on `archive` are marked as superseded by this run.
