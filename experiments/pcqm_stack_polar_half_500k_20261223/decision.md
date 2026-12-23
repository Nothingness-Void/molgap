# Decision: polar H on the compiled half-front chain (500K)

**DO_NOT_ADOPT** (frozen rule of `protocol.md`; numbers in `result.json`; 2026-12-23).

## Primary (dev rows [501000, 550000), mean of seeds 43 and 44)

| Comparison | Delta meV | 95 % interval |
|---|---:|---|
| stack - heavy chain (primary) | +0.02 | [-1.24, +1.12] |
| stack - polar H with full front | +1.15 | [+0.47, +1.78] |
| stack - half front, no H, 60 passes | +0.23 | [-0.88, +1.20] |
| stack - stored C1 (92.005) | -0.48 | [-2.06, +0.91] |

Dev MAE (meV), seed 43 / 44: stack 91.58 / 91.46; heavy 91.55 / 91.46; polar full front 89.75 / 91.00.

Total chain time (sum of pass seconds): stack 8.53 / 8.60 h; current chain 12.93 / 12.59 h; half-front chain 9.90 / 9.56 h.

## Reading

- The point estimate is not below 0, so the rule says no. The stack is not measurably different from the current
  chain and is about 4 h shorter; that time saving comes from the half front, fewer front passes and compile, all
  measured elsewhere. Nothing here shows a gain from the hydrogens on this chain.
- Against the replicate's polar-H full-front lanes it is worse by 1.15 meV. Cause not isolated: front size, front
  passes and compile changed together.
- Report-only, sel rows [600000, 650000), local pure-2D inference: stack - heavy -0.96 [-2.11, +0.27], stack - polar
  +0.41 [-0.35, +1.18]. Different rows from dev; it does not change the verdict.
- Not claimed: anything about full scale, a single change in isolation, or the tail or official valid rows (not read).

## Flags

`BEHIND_POLAR_FULL_FRONT`.
