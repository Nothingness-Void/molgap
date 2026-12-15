# Kaggle accounts and exceptional operations

Read this for account selection, direct legacy CLI use or a platform identity
error. The unified submit route already enforces credential-owner, slug and
quota checks; do not repeat them manually.

## Select an explicit credential file

Account labels, owners and fixed-data records are in the
[Kaggle README](../../../platforms/kaggle/README.md#accounts). Use the selected account's exact dataset pins.

On this desktop the credential inventory is `D:/下载/Key`; the default Kaggle
configuration may be a junction. Kaggle1 uses `D:/下载/Key/.kaggle1_cli/kaggle.json`. Pass the selected file explicitly rather than
changing global login or printing its contents. To answer a quota question:

```powershell
& $python platforms/local/run.py --profile $profilePath --script platforms/kaggle/check_quota.py -- --credentials "selected=$credentials" --json
```

This makes a read-only API request. It is not an extra submission prerequisite.
Missing or failed observations are not zero usage or available compute.

## Resolve an uncertain response

Use the retained response's actual `kernel`/`url` and version, not
`requested_kernel`. Title-generated slugs can differ; version number and script
version ID are different fields. On 403/404 after an accepted push, inspect that
response and the owning account's authoritative observation before changing
credentials. An absent physical identity remains unknown, not a new job.

For `SOURCE_UNKNOWN` on the frozen family route, keep the original prepared directory and operations
journal and rerun the same `submit_workflow.py` command; it may submit once the source is reconciled. Do not call
dataset creation separately or delete a lock while its process is active.

Retain pinned initial tensors when required: constructors with the same seed can
differ across runtimes. Never weaken state hashes to bypass an initialization
failure, and do not classify that infrastructure failure as a negative model.
