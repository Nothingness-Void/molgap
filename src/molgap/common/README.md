# Common helpers

Small mechanisms shared by desktop, server and platforms. They import nothing from the layers above
and grant no authority to run, submit or accept anything.

| Module | Owns |
|---|---|
| `spec` | Strict parser and contract types for `experiment.json`; callers pass the catalogs (`experiment_spec` binds the reviewed ones) |
| `wire` | Canonical JSON and stable fingerprints |
| `paths` | Portable, repository-confined paths |
| `io`, `atomic` | Atomic replace and no-clobber publication |
| `transport` | `download_pinned_files`: exact allowlist, SHA256, no overwrite |

Kaggle account and SDK helpers live in `platforms/kaggle/molgap/`. Import the submodule you need. After
a change run `scripts/run_suite.py --changed`.
