# RML Interfaces

Reference for `molgap.research_memory`: commands, record formats, planning, and which checker wins.
Source: `src/molgap/research_memory/`.

## Invocation

```text
.venv\Scripts\python.exe platforms/local/run.py --module molgap.research_memory -- [--repo-root ROOT] <subcommand> ...
```

`<subcommand> --help` owns flags and choices. Exit `0` success, `1` failed check, `2` usage error.
Set `PYTHONIOENCODING=utf-8`; in a worktree, `run.py` runs that worktree's code.

## Planning and query (read-only)

They read derived indexes and per-trajectory analysis files without verifying hashes; `--ref REV` adds
cards committed only on another revision (local wins).

| Command | Output |
|---|---|
| `cards [--outcome O] [--term W] [--compact]` | one card per trajectory |
| `lookup --mechanism W`, `--family`, `--failure-mode`, `--term` | AND-filtered matches, unfalsified families, search terms |
| `levers --family F` | tested arms with outcome, `effect_meV`, failure mode |
| `gaps` | single-trajectory families and cross-scale contradictions; prompts, not findings |
Older uncarded runs are listed in `experiments/pcqm_k1_complete_local_audit/historical_evidence.md`.

### Planning with the evidence

1. `lookup` and `levers` for the mechanism, trying synonyms (`mechanism` mixes slugs and prose).
2. Open each match's `decision_ref`; cards are pointers, not evidence.
3. A `null` effect means unrecorded or seed-noise only, never zero. `attribution_label` is a weak
   agent interpretation.

## Saved-prediction analysis (`analyze`)

Reads two or more torch files with matching `source_idx`, `target_eV`, `prediction_eV`; `--op` is
`paired`, `ensemble-curve`, `residual-corr`, `summary` or `floor`. Output is `posthoc: true`, never a
gate. It refuses a missing `--role-id`, the protected roles (`official_validation`, `test_dev`,
`test_challenge`, `tail_holdout_v1`), and an `--out` under `research_memory/` or `experiments/`.

## Integrity, maintenance, replay and writing

| Command | Behaviour |
|---|---|
| `check --frozen [--portable]` | recompiles derived indexes and compares bytes; `--portable` also checks Git cleanliness and local artifacts |
| `validate` | full schema, pointer and bound-byte check; needs the primary checkout's artifacts |
| `status`, `doctor` | summary; completeness report (`--clean-staging --apply` is the only delete) |
| `rebuild` | regenerates `derived/` after a standalone canonical edit, never after a closure |
| `terminal-rebuild --trajectory PATH` | recovery after a failed closure index update |
| `replay-pool`, `backtest-screening`, `backtest-policy` | read-only; run `validate` first |
| `plan`, `finalize`, `terminal-pipeline`, `legacy-terminal`, `recover-trace`, `package-ready` | low-level writes, called by `cli close` and `platforms/local/accept_run.py`; see `--help` |

## Data contracts

Discovery scans `experiments/` for `v5_evidence.json`, `trajectory.json`, `trace_manifest.json`,
`comparison_readiness.json`, `reference_bundle.json`, `target_transform.json`, `costs/*.json`,
`roles/*.json` and `handoff/READY_FOR_DESKTOP.json`.

### Outcome vocabulary

`ACTIVE` (open), `NO_TRAIN`, `POSITIVE_UNDER_CONTRACT`, `NEGATIVE_UNDER_CONTRACT`, `POSITIVE_BELOW_GATE`
(favorable, below the material gate), `INCONCLUSIVE`, `STOP_FOR_COST`, `DUPLICATE_EVIDENCE`,
`INFRASTRUCTURE_ONLY` (no science), `READY_FOR_DESKTOP`, `CLOSED` (no candidate verdict, usually the
same-job reference arm).

### `decision.facts` (`molgap-closure-facts-v1`)

Allowed keys: `format`, `failure_mode`, `search_terms` (at most 8), `effect_meV`, `ci_meV`, `source`.
A non-null `effect_meV` needs a reference arm closed `CLOSED` and a `source` whose `pairs[]` delta,
interval and prediction hashes match; otherwise `effect_meV`, `ci_meV` and `source` are all `null`.

`failure_mode` values: `infra_failure`, `gate_or_cost_stop`, `lost_at_scale`, `early_gain_fades`,
`endpoint_regression`, `below_gate`, `confounded_change`, `comparator_missing`,
`discriminator_missing`, `boundary_pass`.

### Errata, hashes, derived files

An erratum (`experiments/<q>/errata/*.json`, `molgap-erratum-v1`) excuses only a narrative `.md` hash
mismatch inside its own experiment, only for `validate`, with both digests exact. It never covers
checkpoints, predictions or JSON records. Bound artifact hashes fail closed in `validate` and strict
acceptance; `check --frozen` proves index freshness only. Never hand-edit `research_memory/derived/`.
Replay comparability comes from accepted strict comparison reports; equal unknown fields are not
comparable. Change a policy selector only as a new policy version.

## When verifiers disagree

| Situation | Which one wins |
|---|---|
| `validate` passes with a narrative erratum, `accept_run.py --strict` is `BLOCKED` | strict recheck governs replay, comparison and promotion |
| `check --frozen` passes, `validate` fails | `validate` |
| `validate` passes, `check --frozen --portable` fails | both: valid locally, not portable; report the missing artifacts |
| Card or label vs decision file | the decision file ([AGENTS](../../AGENTS.md#authority)) |
