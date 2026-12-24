# MolGap Research Memory Layer

RML is the committed, pointer-only index over research evidence. It never replaces an experiment's
`decision.md`, acceptance records, `CURRENT_STATE.md` or the remote scheduler. Inputs live beside
their experiment (`trajectory.json`, `costs/*.json`, `roles/*.json`, `trace_manifest.json`);
everything under `derived/` is generated, never edited by hand.

Commands, record formats, the planning recipe and which checker wins are in the
[interface reference](../docs/operations/RML_INTERFACES.md). For failure modes by model family read
[derived/families.md](derived/families.md).

Query before a new question; a lookup is not a substitute for reading the linked decision. Missing
historical facts stay missing. No command submits training, opens protected data or changes a gate.

Bound files are checked byte for byte: paths outside `experiments/` and the policy folder need
committed `-text` Git attributes before publication. A fresh worktree lacking ignored weights passes
`check --frozen`; report `--portable` gaps as they are and do not download history to force a pass.
Explicit versioned rules belong in the [policy registry](policies/README.md).
