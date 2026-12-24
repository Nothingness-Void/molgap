# Unified local CLI

`platforms/local/run.py -- <command> --help` is the authority for flags and schema choices. Every
stdout reply is one JSON object. Exit `0` success, `1` blocker or failure, `2` bad argument or input.

## Commands

`whoami`, `submit`, `status`, `retrieve`, `close`, `reindex`, `import-closure`; the
[lifecycle map](LIFECYCLE_MAP.md#commands) orders them. `submit`, `status` and `retrieve` read
`experiments/<q>/experiment.json` and call `platforms/<name>/adapter.py`.

## Closure rules

- `close` has two steps: `--execute` registers (RML terminal, index, local commit); `--execute --push`
  merges or archives, removes the worktree and pushes.
- A successful closure already rebuilt the derived RML; do not run `rebuild` again. If only that index update
  failed: `platforms/local/run.py --module molgap.research_memory -- terminal-rebuild --trajectory TRAJECTORY`.
- A protected role is `untouched` only from observed facts; otherwise write `unknown`.

The old strict route (freeze, package, preflight, launch receipt, strict acceptance) is gone. Its last
version is git tag `strict-route-final`; a run prepared by it closes from that tag, or as a legacy package
([RML](RML_INTERFACES.md)).
