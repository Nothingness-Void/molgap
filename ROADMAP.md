# Roadmap

This file owns task order, triggers and exits. [CURRENT_STATE](CURRENT_STATE.md) owns live state;
experiment decisions own evidence; [README](README.md#work-tracks) defines the tracks. Commands are in
the [lifecycle map](docs/operations/LIFECYCLE_MAP.md). Nothing here grants compute or authority.

## Goal and active queue

Select a direct-Gap PCQM4Mv2 model under its frozen contract; desktop and server stay independent.

| Priority | Task | Trigger or exit |
|---|---|---|
| Next | Full-scale polar-H retrain | Needs sizing and the user's release; exit: set in its own protocol |
| Conditional | Final official test-dev submission | Explicit user authority after full-run and official-validation acceptance |

Closed questions need no queue action: read their decision and never reopen them by a seed or
schedule change, blind retry or scale-up.

## Rules

- External evaluation needs a frozen full-scale candidate; production promotion needs the fixed Track A
  gate, then loader, registry, hashes, latency and smoke tests in one decision.
- Track B screening never changes the production registry. Architecture claims use random initialization.
- Never tune on common, OOD, P8-hard or sealed data. QM9 and PubChemQC are inspiration, not gates.
- A new pure-2D discovery changes information flow or a declared learning constraint and names its
  cheapest falsifier; a failed one is not retried as a seed or schedule variant.
- Router, MoE, OOF gain labels and dataset replacement need a new question written here first.
- Geometry keeps ETKDGv3+MMFF consistency; invalid molecules stay visible with reason codes; historical
  v3 Delta/UQ is not calibrated for repaired-2M.

## Track A delivery queue

Valid, but not overriding Track B unless the project objective changes.

| ID | Task | Trigger |
|---|---|---|
| P10.2 | Batch SMILES to B3LYP CSV with provenance and rejection reasons | Track A bundle frozen |
| P10.3-P10.4 | Applicability gates and a disagreement OOD signal (never called calibrated UQ) | Before database generation |
| P10.5 | Layered real-capability sounding | Before public accuracy claims |
| P10.6-P10.7 | Commercial-molecule universe and versioned B3LYP database | 10K pilot and inference contract pass; P10.2-P10.5 done |
| P11 | Package, expose and document the database | P10 exit gate passes |

## Conditional

Reopen the PairGPS2D sealed test only with explicit authorization; add a solid-state Delta head for a
specific experimental target, wider elements or NNP geometry only when residual evidence asks, and
paper figures when an academic delivery is requested. Earlier text: `git show 6594881a6:ROADMAP.md`.
