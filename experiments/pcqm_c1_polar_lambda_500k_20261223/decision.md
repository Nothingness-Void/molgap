# Decision: denoise weight 0.1 on the polar-H C1 (500K)

**ADOPT** (frozen rule of `protocol.md`, no flags). Seeds 45 / 46 (`protocol_addendum_1.md` part A): **SUPPORTS**.
Numbers in `result.json` and `result_local.json`; 2026-12-23. Gain is small.

## Primary (dev rows [501000, 550000); new C1 minus stored polar C1 of the same seed)

| Comparison | Delta meV | 95 % interval |
|---|---:|---|
| seeds 43 / 44, Kaggle T4 (decides) | -0.30 | [-0.55, -0.03] |
| seed 43 | -0.01 | [-0.41, +0.43] |
| seed 44 | -0.59 | [-0.95, -0.24] |
| seeds 45 / 46, local 5060 (confirmation) | -0.66 | [-1.05, -0.30] |
| seed 45 | -1.08 | [-1.81, -0.40] |
| seed 46 | -0.24 | [-0.58, +0.15] |
| four seeds (secondary) | -0.48 | [-0.69, -0.27] |

Dev MAE (meV), seeds 43-46: new 89.75 / 90.41 / 89.46 / 89.74; stored polar 89.75 / 91.00 / 90.54 / 89.98.
Chain time, seeds 43 / 44: 10.96 / 11.04 h against 11.83 / 12.01 h for the stored polar chain.

## Reading

- What is adopted is the recipe **weight 0.1 plus compiled forward**. The delta cannot be split between the two:
  compile alone measured +0.16 [-0.29, +0.59] once. Seeds 45 / 46 also change the machine.
- One of the four seeds is flat and one interval reaches 0.
- Scope: the polar-H 500K chain only. It does not by itself make polar H the default and says nothing about heavy
  atoms or full scale. `pcqm_polar_h_replicate_500k_20261216` stays NOT REPLICATED under its own rule.

## Whole polar-H recipe against the heavy-atom chain (report only, post hoc)

New C1 on the polar-H chain minus the replicate's heavy 35-pass lanes of the same seed: -1.80 / -1.05 / -2.44 /
-1.75, mean **-1.76 [-2.72, -0.83]** meV. Against the single stored default C1 (92.005), seeds 43 / 44: -1.93
[-3.30, -0.66]. The comparators ran in other kernels; dev rows have been read many times.

The heavy 500K fronts were trained without hydrogen information. The recorded full-scale two-stage run used a front
with hydrogen auxiliary targets (`pcqm_tgt_m1_full_hreg_ims_20261205`), so part of this gain may already be in the
full-scale number. Not measured.

## Frozen front swap (`result_swap.json`)

`PARTLY_OR_UNCLEAR`: the half front accounts for 0.55 meV [-0.11, +1.18] of the 1.15 meV gap of the stack experiment;
the two seeds disagree (1.22 and -0.12).

## Correction to `pcqm_stack_polar_half_500k_20261223/decision.md`

Its "Reading" says front size, front passes and compile changed together against the polar full-front lanes. Front
passes did not change (35 in both). What changed: front size, compile, batch order.

## Not claimed

Anything about full scale, about reaching 79 meV, or about tail or official valid rows (not read).
