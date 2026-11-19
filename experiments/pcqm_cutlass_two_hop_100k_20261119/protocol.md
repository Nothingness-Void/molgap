# CutlassGT two-bond shortest path, local 100K

2026-11-19 JST. The user authorized one candidate on the local RTX 5060.
The two saved RTX 5060 controls are not retrained.

Keep the prepared 5-layer, 256-wide CutlassGT architecture, initialization
and graph inputs. Add +0.5 to each attention logit between real atoms whose
shortest covalent path is exactly two bonds. Reuse the second WIRE walk
power, exclude self/one-bond pairs and the virtual node, and share the fixed
scalar mask across layers and heads. No new trainable parameters or pair
state. Related shortest-path and virtual multi-hop work in the desktop RML
used other backbones; the question here is the isolated two-bond cue in CGT.

Reuse the prior local contract: fixed 100K train / 50K internal development,
seed 42, FP32 without TF32, physical BS128, identical AdamW and warmup/cosine,
60 passes, select EMA 0.999, report auxiliary EMA 0.9999. No tail, official
validation, test, or remote release.

Compare on all 50K aligned rows with paired bootstrap (2,000 draws, seed 42).
Against retained CGT, target at least 3 meV improvement with upper 95% bound
below zero. Report distance from retained GPTrans-T and measured train plus
development wall time versus both controls. The speed objective is less than
GPTrans-T's 4,542.38 seconds; reaching its MAE while faster is the joint target.
This is a cross-invocation local comparison, not same-job replay or scale-up.

Retained run IDs: `local-pcqm-cutlass-100k-20261119-s42` and
`local-pcqm-gptrans-100k-20261119-s42`, both under `D:/molgap-artifacts/runs`.
