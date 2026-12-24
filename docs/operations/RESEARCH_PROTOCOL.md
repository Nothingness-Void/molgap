# Research Protocol

How to keep a conclusion valid. The experiment steps and limits are in
[AGENTS.md](../../AGENTS.md); frozen experiment contracts stay authoritative for their runs.

## New research question protocol

Look the question up once before proposing it: `rml lookup --mechanism <word>`, a text search of
`experiments/*/decision.md`, and [families.md](../../research_memory/derived/families.md) for a new
direction. A closed negative blocks only the same mechanism in the same setting. Then write
`experiments/<q>/protocol.md`, at most one page, before the first result: question, the one change,
control, decision line, seeds, budget, data rows.

A full-scale run or a change to the recommended model also writes a `record_mode = prospective`
`trajectory.json` before training, with the baseline deficiency, supporting evidence, an alternative
explanation, the cheapest falsifier, reference identity, role use, expected cost and the decision it
should change. Historical evidence enters only as `retrospective_partial`, from existing records.
Never invent a hypothesis, cost, role use or trace after the fact; unknown stays unknown.

Valid endings include `NO_TRAIN`, `NEGATIVE_UNDER_CONTRACT`, `INCONCLUSIVE`, `STOP_FOR_COST` and
`DUPLICATE_EVIDENCE`.

## Comparison and promotion

A promotion claim needs what its contract names, typically: source and config identity; data, row,
feature and target identity; seed, precision, optimizer, schedule, loss, exposure and selection rule;
a strict reference with aligned `source_idx`; finite predictions; artifact hashes; paired comparison
with uncertainty; role history; actual cost.

- A missing reference means pending, not an automatic baseline rerun.
- Row bootstrap does not measure training noise; a material gate is not a measured variance.
- A dev set reused for selection is not independent confirmation.
- Mechanical acceptance, scientific verdict, transfer, budget and full-scale handoff are separate
  states. Never collapse them into one `accepted=true`.
- `READY_FOR_DESKTOP` is a strict evidence package, fail-closed under RML. It wakes nothing,
  submits nothing and consumes no protected role.

## Terminal attribution before another module

After a trained module's terminal result, write two or three lines on the likely reason beside its
decision, before proposing another module. For an infrastructure failure or `NO_TRAIN`, the reason
and the missing discriminator are enough.

- Do not call underfitting, overfitting, too little exposure or module harm from one endpoint score
  or from train and dev metrics that are not the same metric. Write `insufficient_evidence` when the
  comparator, fixed cohort, trace or checkpoint is absent.
- Label any slice or fit chosen after the fact as post-hoc; it never promotes.
- Keep the accepted verdict. Do not make a reference or a repeat run only to finish an attribution.

## Early stopping and screening

Do not turn on a new early-stop or screening rule from partial curves. Backtesting needs comparable
traces: same contract, data, rows, architecture, optimizer, schedule, precision, EMA meaning, target
transform, selection role, endpoint and x-axis. Compare by optimizer steps or samples seen, not by
epoch number across dataset sizes. Otherwise the answer is `insufficient_evidence`; never replace a
missing rate or saving with zero. A new rule is calibrated prospectively before use.

## Spending

The aim is the least new evidence that justifies the next decision. Measure load, transfer, forward,
backward, evaluation and checkpoint time before changing a contract for speed; batch, precision,
optimizer, schedule and sampler changes are new contracts unless shown equivalent.
