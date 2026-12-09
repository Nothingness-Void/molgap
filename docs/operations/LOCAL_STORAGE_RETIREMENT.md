# Local storage lifecycle

BRANCHES.md owns branch routing. Experiment contracts/decisions and remote durable
artifacts own scientific facts. A physical checkout is temporary execution space;
its removal does not close science, adopt a model, cancel a job or release training.

## Keep and retrieve by question

Keep canonical RML/decision metadata and the necessary selected/replay weights,
source/configuration identities, hashes and durable remote locators for the question
being used. Preserve required unique predictions, traces and resumable states under
the applicable contract. Never discard the sole copy of private source or evidence.

Do not hydrate an inherited experiment/RML catalog. Before downloading, name an
explicit artifact allowlist and estimated total size, check existing verified
custody, then retrieve only those artifacts. Unknown size is unknown, not zero.
Reproducible caches, bytecode, dependency/build bundles and transport copies are
temporary; retain their identity/rebuild or retrieval instructions instead of all
copies. Keep one verified necessary artifact copy; a hardlink alias is not another
independent backup or another allocation of logical bytes.

## Tier-1 default closure cleanup

Rehearsal, steptime, smoke, unit and staging outputs must use
`scratch_root/ephemeral` via `tier1_ephemeral_dir`. Its `ephemeral_lease.json`
blocks reuse by a live owner; only a dead owner's auto-clean directory is
reclaimed, and unknown leases or closure opt-outs are refused.

Canonical RML closure runs `cleanup_tier1_on_closure` by default; set
`MOLGAP_CLOSURE_CLEAN_TIER1=0` to opt out. It skips live-PID leases, never
traverses junctions/symlinks (it unlinks the link only), writes a durable
retirement receipt before the first delete, and reports unmanaged `artifact_root`
directories read-only while warning below 30 GB free. A storage error never fails
the closure. Add `--tier1` for the same bounded dry run or `--tier1 --execute` to
delete; it takes no candidates and excludes `--report`/`--dedupe`.

## Inspect disposable preparation caches

Use the configured interpreter and the existing checkout wrapper:

```powershell
& $python platforms/local/run.py --profile $profilePath --module molgap.local_storage -- --profile $profilePath --repo-root .
```

This bounded listing reads direct scratch and runtime-cache entries without
opening payloads. To remove a reported `DISPOSABLE_RETIRED_CACHE`, add its exact
`--candidate` path and `--execute`. Execution rechecks the selection and removes
only the generated files in an atomically retired `.incomplete-*` cache directory.
An ineligible selection blocks the batch before deletion begins.

Add `--report` for a read-only per-run measurement of `artifact_root` by
file-name category and groups of byte-identical large files; it never deletes.
Categories, duplicate bytes and existing aliases do not authorize removal or
prove immutability: resume writers use `shutil.copy2`, so linked outputs could
change together or raise `SameFileError`; stopping jobs does not make later
writes safe. Logical size is not physical allocation, and `reclaimable_bytes`
remains unknown. `--dedupe` stays read-only and blocks `--execute` before
scanning; earlier hardlinks remain shared pending owner review. Existing
`*.dedupe-tmp` files are preserved and excluded, not cleaned up.

Normal invocation scratch still cleans itself on exit. Unknown-ownership
scratch, package locks/staging and complete caches stay report-only; age is not
proof of disuse. This does not retire worktrees or scientific records.
Interrupted removal reports `STOPPED`; inspect before retrying.

Successful preparation retires earlier unpublished failed preparations only when
payload bytes match the verified replacement; unique files, uncertain publication,
journals and links block it. A compact receipt survives and interrupted deletion
resumes against it. Completed empty receipts move to
`local_preparation_failures/completed/` and are not rescanned; cleanup stays bounded.
After a Kaggle submission reaches `BOUND`, journaled cleanup removes verified
upload payload copies and `source_roundtrip`; failed/unknown publication keeps
recovery inputs. Explicit resume uses a temporary view from the retained frozen
package checked against the upload receipt, removed on success or failure.
Missing/changed originals stop recovery without authorizing downloads.

Recipe metadata `resume_keep_count` retires older exact-duplicate resume packages;
omission preserves behavior, and it never authorizes deleting unique states or
evidence. These paths do not sweep legacy complete caches, evidence or active worktrees.
New source packaging uses locked `runtime-cache/bounded-v1`, isolated from legacy
builders; busy caches fall back to direct packaging, each run keeps an independent
package, and `MOLGAP_SOURCE_CACHE_MAX_ENTRIES` selects 0-128 completed entries
(0 bypasses caching). Only recognized generated entries are eligible; old roots
stay report-only and cleanup failure cannot invalidate the run's package.

New resume chunks may share unchanged payloads with the preceding verified
immutable bundle of the same owner/attempt; mutable training outputs are always
copied, unsupported hardlinks fall back to verified copies, and shared names are
not independent backups. Unique checkpoints/curves stay; partial old chunks are
reported and preserved, and retention cleanup cannot fail a committed checkpoint.

## Retire physical checkouts

1. Identify the exact owner, HEAD/ref, source/configuration and scientific status.
   Check active local process/editor dependencies before removing its path.
2. Preserve exact staged, modified, deleted and untracked source/RML state in a
   recoverable snapshot. Inspect ignored files for unique source/evidence/artifacts.
   Retain immutable source and verified recovery/archive refs before deleting refs.
3. Hash and verify required unique artifacts in durable custody; record manifest,
   remote identity and retrieval instructions. Preserve unresolved qualifications
   and unknown remote state without rewriting canonical evidence.
4. Verify recovery and the resolved target path, then remove the worktree and its
   disposable local payloads. Skip reparse/junction traversal; remove links only.
   Reuse the primary .venv; never delete its target through another checkout link.
5. Keep the primary checkout and worktrees needed for active local work. Completed
   work retires promptly; pending science may also use cold snapshots. Positive
   unadopted work stays unadopted. Restore only the owner needed for later work.

## Availability and retirement index

Record eviction and actual availability in a separate local overlay linked to
verified custody/retrieval receipts. Do not change frozen artifact hashes or
scientific records to disguise absent local payloads. Existing portable validators
remain unchanged; report missing artifacts and check scope honestly. Generated RML
indexes/completeness reports are navigation, not primary scientific evidence.

The [retirement index](LOCAL_RETIREMENT_INDEX.json) is the portable lookup for
owner ID, original HEAD, verified archive/snapshot ref, scientific status, physical
disposition, repository-relative canonical path and external custody-manifest SHA256.
It is generated from verified retirement receipts; only a published, verified
entry establishes snapshot custody. It carries no payloads or new scientific
schema/runtime. Restore from its exact ref and custody manifest, not a retired
absolute directory name.

### On-demand historical recovery

A failed global `check --frozen --portable` is an availability report, not a
request to hydrate the historical catalog. Keep its failure visible. For the
question being investigated, resolve the frozen SHA through the published
retirement receipts, then verify the candidate bytes before using them. The
existing read-only lookup accepts an original absolute path or SHA:

```powershell
& ./.venv/Scripts/python.exe <cleanup-root>/payload-retirement/resolve-local-availability.py <original-path-or-sha256>
```

Its index and the custody journal are hash-bound by this document's linked
retirement index. Multiple matches are historical layers: consult the current
bounded37 overlay before treating an earlier exact keeper as recoverable.
If this lookup has no match, inspect the relevant owner's custody manifest and
the journal, rather than infer loss from a missing old filename. An endpoint
extraction with a different SHA cannot restore the original optimizer/RNG state
or native proof. A cache can be regenerated only within its applicable authority.
For strict replay, archive the union of output-manifest files, native certificate
dependencies, execution retention and terminal bindings. Preserve original paths
and byte SHA256 in the custody index. Restore bound files at their exact paths.

The 2026-10-25 hop-fusion follow-up classified the portable failure: 103 entries cover 93 paths, 53 match the availability overlay and one more the custody journal; 38 entries have exact-SHA cold copies (29 files, 31605413 bytes), with overlap, and 15 entries remain unresolved in the four checked cold roots. The global check was not rerun or declared passing; see [the local audit](D:/molgap-artifacts/reconciliation/k1-hop-fusion-qualification/custody_gap_audit.json).

That audit also resolves `pcqm-k1-v4-100k-reference-s42`: the external locator ending in `pcqm_k1_v4_reference_s42_v2/best_development_payload.pt` has an exact local keeper at `platforms/_records/scnet/k1_v4_reference_payload/neural_atom_k1_v4.pt` (801959 bytes, SHA256 `966ed31ba25e024aa82d8032e7ab6e2797402e5845a01888c8f3cfd4c084da91`). The retirement journal records that same-byte alias; rehashing without loading tensors did not change the completed diagnostic. The historical K1/PairToken matrix SHA `c52e944def35d8d9ccb41011c9cf820182702c1a9006189b6fc488397169edbb` remains unresolved in the inspected receipts and local paths; neither finding establishes a new strict comparison.

## Stage 0B measured steady-state ceiling

Conservative Stage 0B reclamation freed 4.139 GB (49 verified auto-closed files = 4.024 GB, 35 staging entries = 0.115 GB; zero protected weights or predictions removed; `ppgn-sswl-500k-20261203` held fail-closed; `tgt-sub20m-500k-20261208` and legacy cleanup-retained untouched), bringing G7 dynamic usage from 94.842 GB to 90.657 GB and auto-closed regenerable redundancy to 0 GB. See [0b_bytes_20261209.json](D:/molgap-artifacts/retirement/0b_bytes_20261209.json).

Measured irreducible floor is 26.958 GB (protected weights 18.359 GB + predictions 0.884 GB + legacy cleanup-retained 7.715 GB), exceeding the 20 GB default steady-state target; the remaining gap to the 60 GB G7 threshold comes from unmerged Dec 4-8 worktrees/artifacts, worktree-guarded `stage1b-matched-500k-20261202` (10.343 GB), and repo-ignored historical records (11.2 GB). Steady-state ceiling is therefore recorded at the measured 27.0 GB floor until Stage 4 remote-verified cold archiving is triggered after Stage 3 closure.
