# Local storage lifecycle

A checkout is temporary space. Removing it closes no science, cancels no job and adopts nothing.

## Keep by question

Keep RML and decision records, the selected or replay weights, source and config identities, hashes and
remote locators. Never delete the only copy of a checkpoint, result or uncommitted work. Before a
download, name the files and their total size (unknown is not zero). Caches, bytecode, build bundles
and transport copies are disposable. A hardlink is not a backup.

## Tier-1 closure cleanup

Rehearsal, timing, smoke and staging output goes to `scratch_root/ephemeral` with a lease; only a dead
owner's directory is reclaimed. RML closure runs tier-1 cleanup unless `MOLGAP_CLOSURE_CLEAN_TIER1=0`:
it skips live leases, never follows junctions, writes a receipt first and never fails the closure.
`--tier1` previews; `--tier1 --execute` deletes.

## Inspect disposable caches

```powershell
.venv\Scripts\python.exe platforms/local/run.py --profile P --module molgap.local_storage -- --profile P --repo-root .
```

It only lists. Add `--candidate <path> --execute` to remove one reported
`DISPOSABLE_RETIRED_CACHE`. `--report` measures `artifact_root` and groups identical large files; it
never authorizes deletion. Do not hardlink-dedupe: resume writers would change both names.
`platforms/local/reclaim_storage.py` reclaims closed experiments (dry run by default).

## Retire physical checkouts

1. Identify owner, HEAD, source and config and scientific status; check for live processes.
2. Snapshot staged, modified and untracked work; check ignored files for unique evidence.
3. Verify required artifacts in durable custody and record how to retrieve them.
4. Verify recovery, then remove the worktree. Remove links only, never their targets (the primary
   `.venv` stays).
5. Keep the primary checkout and worktrees in active use. Archiving adopts and rejects nothing.

## Availability and retirement index

Record eviction in a separate overlay with custody receipts; never edit frozen hashes to hide a missing
file. The [retirement index](LOCAL_RETIREMENT_INDEX.json) maps owner ID to original HEAD, snapshot ref,
status and custody manifest hash. A failing `check --frozen --portable` is an availability report, not
a reason to download the whole history. For one question, resolve the frozen SHA through the index and
verify the bytes:

```powershell
.venv\Scripts\python.exe <cleanup-root>/payload-retirement/resolve-local-availability.py <original-path-or-sha256>
```

A different-SHA extract cannot stand in for the original optimizer, RNG or native proof. For strict
replay, archive output-manifest files, native certificates, execution records and terminal bindings
together. Known gaps and the 2026-10-25 audit are in
`D:/molgap-artifacts/reconciliation/k1-hop-fusion-qualification/custody_gap_audit.json`; the measured
steady-state floor is in `D:/molgap-artifacts/retirement/0b_bytes_20261209.json`.
