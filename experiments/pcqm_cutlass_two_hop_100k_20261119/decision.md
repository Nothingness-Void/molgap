# CutlassGT two-bond bias: local result

2026-11-19 JST. Do not scale this candidate. The fixed +0.5 two-bond
shortest-path bias missed the 3 meV improvement gate in the
[contract](protocol.md). No depth, width, parameter count, input cache,
initialization or optimizer change.

| RTX 5060 run | Best EMA MAE (eV) | Best pass | Pass 60 MAE (eV) | Train + development |
| --- | ---: | ---: | ---: | ---: |
| Retained CutlassGT | 0.149477 | 29 | 0.154764 | 44.05 min |
| CutlassGT + two-bond bias | 0.149033 | 28 | 0.154563 | 45.54 min |
| Retained GPTrans-T BondLocal + PairUpdateNorm | 0.139748 | 47 | 0.140170 | 75.71 min |

The candidate improves 0.444 meV versus CutlassGT (paired 95% interval
-1.284 to +0.462 meV) and trails GPTrans-T by 9.284 meV (+8.250 to
+10.376 meV). Time increases 3.4% versus CutlassGT and falls 39.8% versus
GPTrans-T. All runs used the same RTX 5060 and 60 passes in separate
invocations. Times include checkpoints and per-pass development evaluation,
not preflight. The candidate still selects early (pass 28), and its development
MAE rises 5.53 meV by pass 60 as online training MAE falls. This static cue
did not resolve that behavior; the result does not test learned pair state.

The chain/triangle mask check passed; initial state and original WIRE
channels matched bitwise on the targeted CPU check. All three outputs passed
mechanical inspection, and the 50,000 prediction rows and targets matched
exactly. Only the candidate ran for this study; no protected split or remote
run. No strict same-job replay claim.

Candidate run `local-pcqm-cutlass-two-hop-100k-20261119-s42/v1` under
`D:/molgap-artifacts/runs` retains the launch receipt, curve, checkpoints,
predictions and hashes. `comparison.json` in that directory binds all three
output manifests and the 2,000-draw paired results.
