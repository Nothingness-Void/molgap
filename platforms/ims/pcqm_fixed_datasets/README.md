# Fixed OGB PCQM4Mv2 Datasets

These are immutable manifest views over already accepted official
PCQM4Mv2 assets on the molecular research server. They do not rebuild graphs or
copy the multi-gigabyte payloads. One hardlinked content store serves four
nested official-train scales:

| Identity | Train | Development | Kaggle1 |
|---|---:|---:|---|
| `ogb-train-100k` | `0:100000` | `100000:150000` | yes |
| `ogb-train-500k-scnet-v1` | `0:500000` | `500000:550000` | yes |
| `ogb-train-1m` | `0:1000000` | `1000000:1050000` | no |
| `ogb-train-full` | all 3,378,606 official train rows | none | no |

The 500K geometry view is byte-identical to the accepted SCNet cache and must
retain aggregate SHA256
`676a506c808402bc16a4437cc02286168239a8dd5de4451e992131eddb4f1b20`.
All graph views use OGB 9-field atom categories, OGB 3-field bond categories,
RWSE16, and the accepted ETKDGv3 plus MMFF94s geometry where geometry is used.

The full official archive is retained as provenance. Official validation is
not a development role, and test roles are never materialized by this adapter.

These datasets are built and accepted, and must never be rebuilt. The builder
and Kaggle export scripts are removed (Git history); their hashes and the
acceptance are recorded in `platforms/_records/ims/pcqm_fixed_datasets_v1/`.
