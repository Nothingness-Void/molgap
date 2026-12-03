# HardMol primitive-key backbone at 100K: decision

Rules applied exactly as in [protocol.md](protocol.md); no threshold changed; development rows 500,000-549,999 and the
fixed EMA readings at passes 20, 40 and 60 only. Mechanical acceptance: [acceptance.md](acceptance.md). Raw labels:
[evidence/analyze.json](evidence/analyze.json) (output of `analyze.py`).

Arm 1 is `primitive` (keys and values from bond and radius-1 group tokens, 5,039,169 parameters). Arm 2 is `atom`
(keys and values from atom states, feed-forward widened 512 to 1088, 5,045,505 parameters). `E = M_primitive(60) - M_atom(60)`,
so a positive E means the primitive arm is worse.

## Numbers (dev MAE, meV)

| Arm | M(20) | M(40) | M(60) |
|---|---:|---:|---:|
| `primitive` | 219.843 | 190.565 | 189.294 |
| `atom` | 190.476 | 168.399 | 163.436 |
| `primitive_hold` | 219.843 (shared) | 190.565 (shared) | 188.502 |
| `atom_hold` | 190.476 (shared) | 168.399 (shared) | 163.990 |

| Quantity | Value (95 % CI) |
|---|---|
| E, annealed (pass 60) | +25.858 (+24.588, +27.078) |
| E, held LR | +24.512 (+23.331, +25.686) |
| Gain path G(20), G(40), G(60) = atom - primitive | -29.367, -22.166, -25.858 |
| `primitive`: L, H, A | L 1.271 (0.761, 1.760); H 2.063 (1.540, 2.590); A -0.792 |
| `atom`: L, H | L 4.963 (4.500, 5.430); H 4.409 (3.865, 4.975) |
| Dev minus last logged train MAE (reported, not gated) | primitive 95.79; atom 74.84 |
| E on hard union (15,786 rows) | +20.559 (+18.259, +23.018) |
| E on the other 34,214 rows | +28.302 (+26.923, +29.693) |
| D = E_hard - E_rest | -7.743 (-10.550, -4.901) |
| Auxiliary ratio of `primitive` M(60) to five references | 1.209 to 1.358 (all above 1.10) |

The five references are other runs and rows (protocol, "References"); the ratio never gates and is computed for the
`primitive` arm only (it is defined for arm 1 only; protocol.md:101).

## Labels (mechanical)

| Rule 1 | Rule 1 (hold) | Rule 3 gain path | Rule 3 `primitive` hold | Rule 4 | Auxiliary ratio |
|---|---|---|---|---|---|
| `reversed` | `reversed` | `grows` | `mixed` | `tradeoff` | `far` |

G is negative, so `grows` means the primitive deficit narrowed by 3.5 meV from pass 20 to 60, not a gain; this label
does not enter the verdict (truth-table row 1 is `any`).

Truth table row used: `reversed` -> `LIMITED_AT_100K`, failure_mode `confounded_change`.

## Decision

- **LIMITED_AT_100K.** RML outcome `NEGATIVE_UNDER_CONTRACT`. Reading: **architecture not rejected, limited at 100K
  and this contrast.** The primitive-key arm is 25.9 meV worse than the atom-key control, in the same kernel, with the
  CI wholly above 0, and the held-LR branches say the same (+24.5 meV).
- Nothing is released: no second seed, schedule change, width change, scale-up or 500K proposal follows without new
  evidence and a person's authorization (protocol, truth table).

## Attribution

failure_mode `confounded_change`. The two arms differ in two ways at once: where keys and values come from, and where
the extra capacity sits (control feed-forward 512 to 1088 at +0.13 % parameters). The run cannot say whether the
primitive keys carry no information or whether a wider feed-forward is simply worth more than they are.

What this run does not support (details in [attribution.md](attribution.md)):

- Single seed. The bootstrap measures dev-row sampling only; this architecture's own init noise is unmeasured. The
  gap (25.9 meV) is far above the borrowed 3 meV threshold; this architecture's init noise was not measured.
- `primitive` shows a larger dev-minus-train gap than `atom` (95.8 vs 74.8 meV). The two metrics are not matched
  (EMA on dev rows against the logged training MAE), so no overfitting claim is made.
- The auxiliary ratio is `far` (1.21-1.36) for `primitive`: it sits well above the cited 100K references. These
  references come from other jobs and rows, so this is context only.
- The slice results (rule 4 and the extra slices in `analyze.json`) are descriptive and post hoc. The `tradeoff`
  label says the primitive arm is also worse on the rows outside the hard union (+28.3 meV); it does not say the hard
  rows were helped. `D` is negative (the gap to the control is smaller on hard rows), a post hoc observation.
- Hypothesis exposure. `repro_hard_points.py` used rows 550,000-569,999 (they are in no Kaggle mount and are not a
  protected role under AGENTS) besides the development rows 500,000-549,999. The design was shaped by it, as the
  protocol states ("Hypothesis exposure"). Rule 4 is a consistency check, not independent validation; rules 1-3 use no
  slice.

No tail set, official valid or test row was read. The pass-60 EMA is a fixed reading, not a pick.
