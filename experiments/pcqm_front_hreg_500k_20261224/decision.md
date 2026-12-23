# Decision: polar H against a heavy chain with H auxiliary targets (500K)

**GO** (frozen rule of `protocol.md`). Scored once, 2026-12-24; numbers in `result.json`, runs in
`evidence/local_run.json`. Full-scale polar H is justified. The result does not say by how much.

## Result (dev rows [501000, 550000), K=1, final EMA; delta meV, negative favors the first side)

| Comparison | Delta | 95 % interval |
|---|---:|---|
| stored polar C1 minus hreg chain, seeds 43 / 44 (decides) | -1.373 | [-2.706, -0.230] |
| seed 43 | -1.888 | [-3.585, -0.417] |
| seed 44 | -0.858 | [-2.094, +0.312] |
| hreg chain minus stored heavy chain (report only) | +0.246 | [-0.338, +0.897] |
| stored polar minus stored heavy (report only) | -1.126 | [-2.353, +0.076] |

Dev MAE (meV), seeds 43 / 44: hreg 91.640 / 91.858, polar 89.752 / 91.000, heavy 91.547 / 91.458.

## Limits

- hreg ran compiled on a local RTX 5060; both comparators were eager on Kaggle T4. Compile alone measured +0.16 once
  (C1 only) and was never measured for M1.
- Polar against the stored heavy chain has an interval that includes 0. The primary excludes 0 partly because hreg
  landed 0.246 above heavy, and this run cannot separate that shift from compile, platform or seed noise.
- Two seeds; seed 44 alone includes 0.
- The stored polar C1 used denoise weight 0.5, not the 0.1 adopted later for this chain.
- 500K does not measure the gain at 3.25M.

## Attribution

- **Validity.** `score.py` asserted equal M2 weights, data, source, seed, batch, passes, learning rate, EMA and
  denoise weight against the stored lanes; only the front (and the compiled forward) differ. All four stages reached
  their fixed pass count. No early stop, no snapshot choice.
- **H auxiliary heads.** No measurable Gap gain at 500K (+0.246, interval from -0.338 to +0.897). The explanation
  "the auxiliary targets already give the polar-H gain" is not supported in this setup.
- **Polar-H nodes.** The positive result belongs to them, not to the `changed_mechanism` named in the trajectory
  (the auxiliary heads), which only strengthen the comparator here.
- **Front distances (post hoc, not promotional).** Final heavy-pair distance MAE is slightly lower with the heads
  than in the stored heavy fronts (0.2133 / 0.2128 against 0.2145 / 0.2146) while pair cross-entropy is slightly
  higher (1.060 / 1.058 against 1.051 / 1.051). Platform and compile differ too; no Gap transfer followed.
- **Open.** Compile or platform against the heads: `insufficient_evidence`. The cheapest falsifier is a heavy lane and
  an hreg lane run on one platform; it is not required for this GO.

## Cost and roles

Local RTX 5060, wall hours from the scheduler records: smoke 0.05; front 1.42 / 1.32; C1 1.03 / 0.89 (seeds 43 / 44).
H sidecar build 185 s on CPU. Dev rows were read; train rows [0, 500000) trained. Tail holdout v1, official valid
and test were not read.

## Not claimed

The size of the gain at full scale, any accuracy at full scale, or a gain from the H auxiliary heads. No full-scale
run is authorized or submitted by this record.
