# Attribution: HardMol primitive-key backbone at 100K

Status: agent interpretation of closed evidence (weak). [decision.md](decision.md) is unchanged and owns the verdict.
Rules: [protocol.md](protocol.md), "Rules" and "Truth table". Numbers: [evidence/analyze.json](evidence/analyze.json).
Dev rows 500,000-549,999 and the fixed EMA readings at passes 20, 40, 60 only. One seed. No tail_holdout_v1, official
valid or test row was read.

## Mechanical labels and the rule behind each

| Label | Value | Why |
|---|---|---|
| Rule 1 (pair effect) | `reversed` | E = +25.858 meV, CI (+24.588, +27.078) wholly above 0: primitive worse than the atom-key control |
| Rule 1 on hold branches | `reversed` | E_hold = +24.512 meV, CI (+23.331, +25.686) |
| Rule 3 gain path | `grows` | G(20) -29.367, G(40) -22.166, G(60) -25.858 meV; G(60) - G(20) = +3.51 >= 3.0 (sign caveat below) |
| Rule 3 `primitive` hold | `mixed` | H 2.063 meV (CI 1.540, 2.590) is >= 1 meV, so not `annealing_driven`; H is below 3.0, so not `unfinished` |
| Rule 4 | `tradeoff` | E on the 34,214 non-hard rows is +28.302 meV (>= 3.0) |
| Auxiliary ratio | `far` | `primitive` M(60) over five references: 1.209 to 1.358, all above 1.10 (never gates) |
| Truth table row | `reversed` -> `LIMITED_AT_100K` | failure_mode `confounded_change` |

## What the evidence supports

- Contract, data, runtime and artifact validity hold ([acceptance.md](acceptance.md)): same kernel, same rows, hashes
  matched, 60 passes per arm, hold prefixes equal to their bases.
- The primitive arm is 25.9 meV behind the atom-key control at the fixed pass-60 reading, and also at pass 20 (+29.4) and
  pass 40 (+22.2). The direction is the same at every fixed reading, so it is not an endpoint artifact of one pass.
- The label `grows` is mechanical and its sign needs care. G is negative, so the primitive deficit fell from 29.4 to
  25.9 meV between passes 20 and 60 (22.2 at pass 40, not monotone). In words: the gap narrowed by about 3.5 meV from
  pass 20 to 60, and is still large. It is not a gain that grows.
- Held LR: the `primitive` hold branch ends 0.79 meV better than annealing (188.50 vs 189.29, A = -0.79); the `atom`
  hold branch ends 0.55 meV worse (163.99 vs 163.44). `primitive` moves little in passes 40-60 (L 1.27 meV), `atom`
  more (L 4.96 meV). The held-LR gap (+24.5) is close to the annealed one (+25.9), so LR annealing does not explain
  the deficit.
- Slices (descriptive, post hoc, non-promotional): the primitive arm trails by +20.6 meV on the hard union and by +28.3
  meV on the rest; D = -7.74 meV (CI -10.55, -4.90). The gap to the control is smaller on hard rows than elsewhere,
  but the CI is wholly above 0 on every listed slice (imine/azo, secondary amine, 2+ aromatic rings, carboxylic acid,
  tertiary amine, no aromatic ring, acyclic, ring >= 7, stereo C=C). No slice shows the primitive arm ahead.
- Optimizer-step exposure is equal by design (784 steps per pass, 60 passes, same batch order and seeds in both arms).
- Native cost: the session took 1.05 h wall on two T4s (`primitive` chain 2,820 s base plus 931 s hold; `atom` chain
  1,962 s plus 655 s). Summed pass times are about 1.44 times higher for `primitive`, and its peak allocated memory is
  about 3.3 times higher (2,984 vs 895 MiB; 4,798 vs 1,026 MiB on the hold branches).

## Not identifiable from this run (`insufficient_evidence`)

- Whether bond and group keys carry no useful information, or whether a feed-forward twice as wide is worth more than they
  are: the arms differ in two things at once (`confounded_change`; protocol "Known confound"). No third arm exists.
- Underfitting, overfitting or insufficient exposure of the primitive arm. The dev-minus-train gap is 95.8 meV for
  `primitive` and 74.8 meV for `atom`, but the dev number is an EMA fixed reading and the train number is the logged
  training MAE; the metrics are not matched and no fixed-cohort train metric exists. No diagnosis is made.
- Whether a 25.9 meV gap could change with another init: one seed, and this architecture's own init noise is unmeasured.
  The nearest noise evidence is other models (3 meV threshold, protocol); it is context only.
- Whether the effect would hold, shrink or reverse at 500K. PPGN's 100K effect disappeared at 500K (protocol), so a
  100K gap in either direction is not a scale prediction.
- Whether the hard-class deficiency of the P1 model is addressable by any architecture: this run shows only that this
  mechanism, at this contrast, did not beat the control. The hard classes were found on rows 500,000-569,999, which
  include the development rows (hypothesis exposure). `repro_hard_points.py` also used rows 550,000-569,999, which are in
  no Kaggle mount and not a protected role. Rule 4 is a consistency check, not validation.
- The absolute standing against GPT-T: the auxiliary ratio is computed only for `primitive`, from references of other
  jobs and rows, so it is context.

## Cheapest falsifier

The confound itself: one more arm with the primitive keys and a feed-forward matched to the control's capacity, or the
control with the standard 512 feed-forward, on the same 100K rows and recipe in one T4x2 session. It would separate
"keys carry no information" from "capacity is worth more than keys". It is not released: protocol and
[decision.md](decision.md) allow no seed, schedule, width or scale repeat without new evidence and a person's
authorization.
