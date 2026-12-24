# Unified local CLI

`platforms/local/run.py -- <command> --help` is the authority for flags and schema choices
(`--profile D:/molgap-machine-profile.json` adds owned scratch). Every stdout reply is one JSON
object. Exit `0` success, `1` blocker, failure or `STAGED_DRAFT`, `2` bad argument or input.

## Commands

The [lifecycle map](LIFECYCLE_MAP.md#commands) orders them: `catalog`, `freeze-input`,
`check-workflow`, `whoami`, `submit`, `status`, `retrieve`, `close`, `reindex`, `import-closure`.
`submit`, `status` and `retrieve` call `platforms/<name>/adapter.py`; `validate-spec` examples are in
`docs/operations/examples/`.

Run-keyed lifecycle (frozen preparation): `locate-run`, `diagnose`, `draft-closure`, `prepare-resume`,
`inspect-output`, `accept-workflow`, `build-resume`, `build-terminal`; strict acceptance of a resumed
run takes `--resume-prepared`. Staging: `prepare-workflow`, `prepare-family-training`,
`prepare-release`, `check-release`, `check-preparation`, `check-acceptance`, `package`,
`source-dependencies`, `preflight`, `plan-prospective`, `launch-receipt`, `workflow-info`, `terminal`,
`accept-terminal`. `platforms/local/accept_run.py` wraps `accept-workflow`.

## Closure rules

- `close` has two steps: `--execute` registers (RML terminal, index, local commit); `--execute --push`
  merges or archives, removes the worktree and pushes. Run the second only with the user's yes.
- `draft-closure --output-dir` must sit under `experiments/<experiment>/` (a repository-root path exits `2`).
- A successful closure already rebuilt the derived RML: do not run `rebuild`. If only that index update
  failed: `platforms/local/run.py --module molgap.research_memory -- terminal-rebuild --trajectory TRAJECTORY`.
- Strict qualification: runtime-certificate scope drift as the sole mismatch allows only an explicit
  `INCONCLUSIVE` closure, never a positive verdict, strict comparison or replay-pool entry.

## Role audits

`draft-role-audit` (also run by `draft-closure`) marks a role `untouched` only from hash-verified
`data_open_provenance.json` covering every invocation, or a structurally verified older package.
Otherwise the role stays `unknown`, which blocks closure unless `--protected-role-use ROLE=STATE`
states observed facts. A resumed first observed run sets `unobserved_earlier_invocation`.
