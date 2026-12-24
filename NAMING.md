# Naming Convention

This file is the single source of truth for repository naming. Names should let
a human identify an artifact's role and scope without opening it.

## Canonical Project Names (Human & Agent Glossary)

| Canonical Name | Meaning / Scope | Deprecated Aliases (Do Not Use) |
|---|---|---|
| `GPT-T` | Primary graph transformer model family (`gptrans_t`) | 第一家族, 主力模型 |
| `DeMol` | Ring cell-complex network model family (`demol_cin`) | 第二家族, 多阶胞腔 |
| `3D-GPT-T` | 500K 3D-supervised GPT-T teacher weights (`P1` 3D checkpoints) | 旧三维教师, P1 教师 |
| `全量集` | 3.25M tail-excluded training split (rows `0..3,249,999`) | 扣尾全量, 325 万集 |
| `开发集` | 50K development split | 5 万集, 验证集 |
| `尾部集` | Offline `tail_holdout_v1` split (rows `3,250,000..3,378,605`, [row count](AGENTS.md#hard-constraints)) | 尾部保留集, 离线集 |
| `IMS` | Molecular Research Server A100 cluster | 分子研究服务器, 超算 |

## Rules

- Lowercase ASCII `snake_case`. Name a directory by role, model composition or question.
- No dates or calendar phases in active directory names, and no `new`, `latest`, `final`, `best`,
  `tmp`, `test2` or `misc`; dates go inside records. Historical names stay only as frozen provenance.
- One experiment directory answers one question and never encodes its conclusion. Run identity inside it:
  `n<train>_<validation>_<test>/<candidate>_<geometry>/seed<seed>/`.
- Model result directories: `[routed_]encoder[_encoder...]_training_rows_version`, encoders in
  data-flow order, `routed_` when not every encoder runs for every molecule; row counts (`100k`, `2m`)
  mean training molecules, never parameters; `vN` bumps only when an accepted change alters data,
  architecture, routing, targets or the inference contract. Legacy `phase8_*.pt` names stay valid.

## Standard files

`README.md` (purpose, pointers), `decision.md` (dated conclusion), `summary.json`, `metrics.json`,
`manifest.json` (inputs, hashes, provenance), `checkpoint.pt` (resume), `model.pt` (selected weights),
`predictions.csv` (only when justified), `train.stdout.log`. Add a prefix only when several same-role
files coexist.

## Placement

Reusable code in `src/molgap/`; thin adapters in the owning `scripts/`; production decisions in
`production/`; question evidence in `experiments/<question>/results/`; caches in `data/cache/`;
selected checkpoints in `models/`; platform submission records in `platforms/`; retired history on the
`archive` branch, never recreated in the desktop tree.
