# Closure, 2026-11-29

Outcome: NEGATIVE_UNDER_CONTRACT for the pre-registered candidate. K1 is archived since 2026-11-18, so there is no follow-up.

## Rule and evidence

`protocol.md` section 4 says: if the Clean-BN EMA model fails non-inferiority (delta MAE below -0.5 meV against 0.140257 eV), close the route as `NEGATIVE_UNDER_CONTRACT`.

| Model | Dev MAE (eV) | Gain vs reference (meV) |
|---|---:|---:|
| Clean-BN EMA (pre-registered candidate) | 0.143099 | -2.842 |
| Raw true EMA, 0.9999, epoch 39 | 0.156533 | -16.276 |
| Single-forward live, epoch 37 (descriptive) | 0.139370 | +0.887 |

The Clean-BN EMA model is 2.342 meV below the non-inferiority bar. The rule gives a negative closure.

## What this does not claim

- The earlier `decision.md` says `NON_INFERIOR_AND_FAVORABLE`. That used the live weights, which are not the pre-registered candidate. Their best epoch was chosen on the same 50K dev rows. The gain (+0.887 meV) is also below the 3.0 meV superiority gate. The contract outranks that label. `decision.md` is left unchanged as the original record.
- The cost gate was not tested. It needs the same hardware as the mean2 control. This run used one RTX 5060 and the control used a T4, so the 42.3 against ~110 ms per step comparison is not valid.
- One seed, one run, no paired interval. No effect size or interval is recorded.
- Only 40 epochs and 31,240 steps. The 0.9999 EMA window is about 10,000 steps, so the lag may be a short-run effect. The 500K idea in `decision.md` was not run.

Roles: only the 100K train shards and the 50K dev rows were read. Official validation, test and tail were not read.
