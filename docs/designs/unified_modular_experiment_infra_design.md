# MolGap 统一开放封闭实验基建

> 历史设计稿，保留当时的目录和命令。现行入口见[实验速查](../operations/EXPERIMENT_QUICKSTART.md)和[平台接入指南](../../platforms/ADD_A_PLATFORM.md)。

*   **Author:** Nothingness-Void
*   **Date:** 2026-12-09

--------------------------------------------------------------------------------

## Overview

这份设计要让一次实验从提交走到关账只需要两次人工决定：开跑前说一句 `GO`，看完证据包后给出裁决。取回、分析、RML 记录、vault 刷新、推送、磁盘回收都由固定命令按固定顺序完成，失败后重跑同一条命令即可续上。

设计由三条硬约束定型：

1.  **七层确定性工程。** 能写成代码、静态检查、契约测试和运行时不变量的，不留给 agent 判断。留给 agent 的只有一张很薄的规则表，并由 `platforms/local/agent_infra_bench.py` 把关。
2.  **三个 10 倍目标。** 本地胶水耗时、动态磁盘占用、agent token 用量，各自压到约十分之一。每个目标都分开写明可压缩部分和不可压缩部分。
3.  **三轴永久可持续。** 以后无论新增模型架构、计算平台还是实验类型，只要用 AI agent、一个计算平台和 RML，就自动继承上面三个 10 倍收益，不改 `src/molgap/` 的核心逻辑。第一次接入时需要的一次性核心改动见 §3，边界见 §3.4。

**改动方式。** 不新增 `src/molgap/` 文件，不新增 Python 注册表，不引入 `molgap.lab`、`model.json`、授权票和功能开关。全部扩展落在已有的模块上：

*   `src/molgap/experiment_cli.py`：新增 `whoami`、`submit`、`status`、`retrieve`、`close` 五个动词；
*   `src/molgap/common/spec.py`（`experiment_spec.py` 是它的兼容入口）：`experiment.json` 新增一个可选的 `contract` 块；
*   `src/molgap/research_memory/roles.py`：受保护角色只定义一次；
*   `platforms/<platform>/adapter.py`：每个平台一个薄适配器，用子进程 JSON 契约与核心对话。

**术语（本设计自定义的，只在此定义一次）。**

| 术语 | 含义 |
|---|---|
| arm（臂） | 一个实验里的一条训练运行。Kaggle 的 Dual-T4 作业在一个 kernel 里同时跑两个臂（`src/molgap/kaggle_unified.py:454-456`） |
| `<q>` | `experiments/<q>/` 的目录名，也是实验的标识 |
| 关账 = 收口 = closure | 把一个已完成的实验写进 RML、合并分支、移除 worktree、过关账闸、推送。顺序见 §5，全文只有这一份 |
| 关账闸 | `platforms/local/close_experiment_gate.py` 的 5 道检查：`evidence_metadata`、`rml_terminal`、`git_branch_worktree`、`obsidian_vault`、`navigation_budget` |
| 棘轮 | 只许减少、不许增加的计数上限 |
| 判负 | 裁决为 `STOP` |
| A1 / A2 / B 组 | 工作区里的三批未提交改动：A1 是同伴 12-05/06 的存储回收与关账闸改动（7 项）；A2 是同伴 12-06 的 IMS v4 多阶段提交改动（8 项）；B 组是本轮瘦身（见 §Detailed Implementation Plan 的“实测前提”）。基线里提交 A1，A2 留在工作区 |

已有术语不在此重复，直接链接：RML 见 [research_memory/README.md](../../research_memory/README.md)；Obsidian vault 见 [VAULT.md](../operations/VAULT.md)；IMS 见 [REMOTE_HANDOFF.md](../../platforms/REMOTE_HANDOFF.md)；`tail_holdout_v1` 与受保护角色见 [AGENTS.md](../../AGENTS.md) 的 Hard Constraints；`SUBMIT_UNKNOWN` 见 `src/molgap/kaggle_submission.py` 的 `PHASE_NEXT`。概念简报见 [unified_modular_experiment_infra.md](unified_modular_experiment_infra.md)。

--------------------------------------------------------------------------------

## The Problem

现在有四个反复出现的问题：

1.  **AI 反复请示。** 冷启动的 agent 分不清“嗯”“可以”“去做吧”里哪些算授权，于是连确定性的本地命令也要停下来问。
2.  **流程分散。** 提交、取回分析、RML 加 vault 三段流程合计约 20 条命令、4 到 5 次人工提示，中间没有事务。上次真实 Kaggle 全流程实测：提交 19.1 分钟，验收 12.7 分钟。中途失败会留下半关账状态，下一个 agent 只能手写胶水收拾。
3.  **D: 盘大约每周写满一次。** 起草时（2026-12-09）实测，MolGap 相关目录共约 115.42 GB：

    | 目录 | 大小（GB） | 性质 |
    |---|---|---|
    | `D:/molgap-artifacts` | 60.96 | 动态 |
    | `D:/molgap-data`（固定共享数据集） | 20.58 | 固定 |
    | 仓库 `D:/文档/molgap` | 20.35 | 其中 `.venv` 6.05、`.git` 0.50 固定，其余约 13.80 动态（`platforms/` 6.605、`experiments/` 4.169、`data/` 2.029、`models/` 0.633 等） |
    | `D:/molgap-cleanup-retained-20261017` | 7.19 | 动态 |
    | `D:/molgap-worktrees` | 6.34 | 动态 |

    这些磁盘数字沿用起草时的实测，修订时没有重测；阶段 0B 开始前要重测一次。固定部分是 20.58 + 6.05 + 0.50 = 27.13 GB；动态部分是 115.42 − 27.13 = 88.29 GB（本文统一称约 88 GB）。此前的文稿把固定部分写成 26.6 GB，漏掉了 `.git`。最大的单项是 `retrieved`，12.49 GB。磁盘大小统一用 GB，沿用测量工具的口径，不区分 GiB。

    旧模型权重没有可用的转移出口：G: 盘报告为 FAT32，单文件上限 4 GB；写入 G: 成功只说明文件进了 C: 盘的 DriveFS 本地缓存，C: 当前剩 64.77 GB。
4.  **核心代码里写死了模型家族和任务。** 每出一个新模型就要改共享代码，随即受到 `docs/operations/INFRA_BUDGET.json` 的限制：上限等于实测值（`src_py_files` 146，`src_py_lines` 43,354，`test_files` 126）。

**起草前核对仓库发现的事实**（它们改变了方案）：

*   工作区共有 414 项改动。B 组 347 项（271 个删除、74 个修改、2 个新增 `src/molgap/kaggle_unified.py` 与 `platforms/kaggle/experiment_ops.py`）；A1 组 7 项；A2 组 8 项；临时文件 51 个；另有未跟踪目录 `docs/designs/` 占 1 项。347 + 7 + 8 + 51 + 1 = 414。用 `git status --porcelain -uall` 展开目录则是 415 行（`docs/designs/` 内两个文件）。
*   `ARCHITECTURE.md` 有 8 处死链，指向 B 组已删除的文件（第 37、39、46、54 行）。检出死链的测试是 `tests/test_repository_layout.py:154`（`test_top_level_document_pointers_exist`，检查反引号路径），不是 `tests/test_documentation_navigation.py`（它只检查 Markdown 链接）。
*   关账闸不只做校验。5 道闸全部通过后，它默认带 `--execute` 调用 `reclaim_storage.py` 删除文件（`close_experiment_gate.py:150-162`）。更早一步，`rml terminal-pipeline` 本身就会刷新 vault 并执行一次全量回收清扫（`src/molgap/research_memory/terminal_wiring.py:656` → `pipeline.py:66` → `pipeline.py:43-45` → `src/molgap/local_storage.py:545-551`）。所以删除不是“只在关账闸里”发生，而是在 RML 终态这一步就开始。
*   删除保护只靠文件名。`reclaim_storage.py:48-51` 的 `KEEP_TOKENS` 共 10 项：`selected_model`、`best_model`、`best_development`、`ema`、`prediction`、`_oof`、`oof_`、`oof.`、`tail_holdout`、`official_valid`，按子串匹配（`:97-100`）。续跑检查点名单 `CKPT_NAMES`（`:47`）是 `last_checkpoint.pt`、`checkpoint.pt`、`latest_training.pt`、`last.pt`。如果某个模型把最终权重只存成 `last.pt`，关账时它会被删。
*   `experiment.json` 的校验是精确字段匹配：`src/molgap/common/spec.py:243` 要求顶层字段恰好是 `schema_version experiment_id logical_run_id arms platform prospective evidence terminal_protocol`，多一个键就拒绝；`platform.name` 是封闭列表（`:255`）；臂的校验绑定家族目录和 PCQM 目标（`:179-181`、`:189`、`:193`、`:214`）。这决定了 §3 的形状。

--------------------------------------------------------------------------------

## Goals

*   **G0 基线封板（阶段 0A）。** 先提交 A1，再提交 B 组并修好所有被删文件留下的过期引用，然后打基线 tag `infra-baseline-20261209`。A2 的 8 项留在工作区，不动。51 个临时文件移出仓库，不提交，不改 `.gitignore`。
*   **G1 人工停顿。** 从提交到关账只有两个停顿点：用户说 `GO`，用户给出裁决。IMS 实验多一次 `CONFIRM_IMS`，关账白名单以外的推送多一次 `PUSH_OK`，尾部集评测由用户点名。用户原话到动作的对应表只有一张，写在 `docs/operations/LIFECYCLE_MAP.md`（§10）。没有 agent 自写的票，没有外部开关。
*   **G2 唯一的关账顺序，可续跑，数据级保护最终权重。** 全文只在 §5 写一次关账顺序。重跑时检查真实的后置条件，不靠日志里的 `DONE` 标记。关账前每个臂必须已经有带保护名的最终权重（§6）。
*   **G3 证据包。** 取回后自动生成只读证据包，建立在已有的 `experiment_cli diagnose` 与 `saved_analysis.run` 之上（§7）。不读也不写 `tail_holdout_v1`，生成后停一次等人裁决。
*   **G4 状态来自真实产物。** 不存逐臂状态文件。臂状态由适配器从 `pause_receipt.json`、`output_manifest.json` 等产物读出，作业状态由一个纯函数算出。暂停原因写进已有的 `pause_receipt.json`，判定暂停只看这个文件，不看退出码。
*   **G5 三轴开放封闭。** 新增模型、计算平台或实验类型，各自只动 `experiments/<q>/` 或 `platforms/<新平台>/adapter.py`，并继承 G10、G11、G7 的收益。机械检查见 §11。
*   **G6 预算规则（唯一一处，其余章节只引用）。** 合入时把每个上限设为当时的实测值：净减则下调；任何上调都要作者明确批准，并写进该次提交的说明（依据 `INFRA_BUDGET.json:3`）。`src_py_files` 的变化必须为 0。测试代码的增量不得超过功能代码的增量。
*   **G7 磁盘水位。** 统计范围只含动态部分（约 88 GB）：`D:/molgap-artifacts`、`D:/molgap-worktrees`、`D:/molgap-cleanup-retained-*`，加仓库里除 `.venv`、`.git` 以外的部分。`D:/molgap-data` 不算。触发线 60 GB（作者已锁定）。D: 剩余空间低于 30 GB 时拒绝新的本地写入和取回，这条线直接复用 `src/molgap/local_storage.py:32` 的 `TIER1_LOW_DISK_WARN_GB = 30.0`。阶段 0B 之后实测稳态上限，目标是 10 到 20 GB；如果 0B 实测显示不可再生文件本身就超过它，则以实测值为准，并记入 `LOCAL_STORAGE_RETIREMENT.md`。
*   **G8 不可再生文件只在远端核验后才离开本地。** 冷归档是有条件的：阶段 0B 给出字节分类后再决定要不要做（§8.3）。任何情况下 predictions 永不删除。
*   **G9 本地 GPU。** 提交前预检一次；训练进程内用 `FamilySession.run(should_pause=...)` 已有的钩子做外部显存看门狗（§9）。不设常驻进程。
*   **G10 本地胶水提速 10 倍。** 只算本地执行部分，不含远程 GPU 时间：提交约 19.1 分钟压到不超过 2 分钟；取回、证据包、关账合计约 12.7 分钟压到不超过 1.3 分钟（78 秒）。`rml check --frozen` 实测 19.23 秒，是验收段不可压缩的下限。绝对数字在阶段 0A 实测分项后锁定。
*   **G11 agent token 压降 10 倍。** 每条命令默认只输出一行紧凑 JSON；一个动词替代约 20 条命令；`whoami` 一次给全状态；RML 只做窄查询；用户话到动作的表很薄。基线与目标都由 `agent_infra_bench.py` 实测。

**Goal、CUJ、验证的对应关系**（验证项见 §Verification Plan）

| Goal | CUJ | 验证 |
|---|---|---|
| G0 | — | 阶段 0A 验收 |
| G1 | CUJ 1、CUJ 7 | `agent_infra_bench.py`（phrase 表任务） |
| G2 | CUJ 3 | 阶段 3 演练（断言回收回执） |
| G3 | CUJ 2 | 阶段 2 演练；证据包受保护路径测试 |
| G4 | CUJ 2、CUJ 5 | 阶段 2 演练 |
| G5 | CUJ 6、CUJ 8、CUJ 9 | 契约测试套件、AST 边界测试、棘轮测试 |
| G6 | — | 每个阶段的 `infra_budget.py` |
| G7 | CUJ 4 | 阶段 0B 验收；阶段 3 演练 |
| G8 | CUJ 4 | 阶段 0B 字节分类；阶段 4 前置条件 |
| G9 | CUJ 5 | 阶段 2 演练 |
| G10 | CUJ 1、CUJ 2、CUJ 3 | 每个阶段报告三段墙钟时间 |
| G11 | CUJ 1 到 CUJ 3 | `agent_infra_bench.py` |

--------------------------------------------------------------------------------

## Non-Goals

*   **不承诺本地总占用缩小 10 倍。** 115.42 GB 的十分之一是 11.5 GB，比固定部分 27.13 GB 还小。10 倍只对动态部分成立，且能否到 10 到 20 GB 取决于阶段 0B 的实测。
*   **不承诺远程训练快 10 倍。** Kaggle、IMS 的训练时间由 GPU 决定，也不含排队时间。
*   **不修改 `close_experiment_gate.py` 和 `reclaim_storage.py`。** 保护放在数据里（§6），不放在调用方。
*   **本轮不改 A2 的 8 个文件，也不碰 `D:/molgap-worktrees/tgt-sub20m-500k-20261208`。**
*   **不做这些机制：** 动态插件注册表、Python `Protocol`、运行时自动发现；常驻进程、心跳、轮询；跨机共享数据库；授权票；功能开关文件；逐臂状态文件；关账日志；推送队列；水位缓存。
*   **`tail_holdout_v1` 没有任何自动触发路径。** 只能由用户点名一个终选 checkpoint。
*   **RML 方面：** 不改写 396 条历史轨迹，不新增第二条写入路径，不把 vault 反向同步回 RML。
*   **IMS 不免二次确认。**
*   **Git 方面：** 不自动解决合并冲突，不 force push，不用 `git add -A`。
*   **不为绕开 `src` 预算把共享逻辑放进 `platforms/`。** 适配器只做平台包装；校验、证据、关账编排留在 `src/molgap/`。
*   **不删除 `platforms/kaggle/retrieve_family_outputs.py`。** 它是 `experiment_ops.py retrieve` 的底层（`platforms/kaggle/experiment_ops.py:83`），还有十多处活跃引用（列表见“实测前提”）。

--------------------------------------------------------------------------------

## Critical User Journeys (CUJs)

### CUJ 1：一句话提交 Kaggle 双臂实验

*   **Given：** 基线 tag 已打；`experiments/<q>/` 已提交，`experiment.json` 带 `contract` 块，或是走已有家族通道的冻结规格；在干净的实验 worktree 里；Kaggle 配额足够；D: 剩余 ≥ 30 GB。
*   **When：** 用户说 `GO`。agent 运行 `submit`（先不带 `--execute`，看计划，再带 `--execute`）。
*   **Then：** 两个 T4 都排上臂；全程不提问；输出一行 JSON，含 `next`。只有一个臂时拒绝提交，除非显式 `--allow-idle-gpu`（`kaggle_unified.py:455-456`）。

### CUJ 2：取回后看证据包裁决

*   **Given：** 所有臂都已终态，或其中一个以 `pause_receipt.json` 标明暂停。
*   **When：** agent 运行 `retrieve`。
*   **Then：** 生成 `evidence_pack.json`；尾部集和受保护角色一行都没读；停一次，向用户呈现裁决；暂停的臂不会被关账（CUJ 3 的前置条件）。

### CUJ 3：关账中途失败后续跑

*   **Given：** 裁决为 `KEEP` 或 `STOP`。`close` 在推送一步失败（离线或非快进）。此前关账闸已通过，并已回收可再生文件。
*   **When：** agent 再次运行同一条 `close`。
*   **Then：** `close` 检查真实后置条件（`trajectory_index.json` 里有已终态的记录；提交已在目标分支上；worktree 已不存在），跳过已成立的步骤，从推送重做。最终权重和 predictions 都还在。推送只含白名单路径。

### CUJ 4：磁盘水位超线

*   **Given：** G7 统计值超过 60 GB。
*   **When：** `whoami` 或任一写入动词发现超线。
*   **Then：** 先报告“可再生文件还有多少、已关账 worktree 有几个”；处理顺序是回收可再生文件、移除已关账 worktree；仍然超线再看阶段 0B 的字节分类，决定是否启动远端核验的冷归档（§8.3）。D: 剩余低于 30 GB 时，写入和取回直接拒绝。

### CUJ 5：本地训练途中用户开游戏

*   **Given：** 本地 RTX 5060 正在训练，提交前预检已通过。
*   **When：** 用户启动游戏，外部显存占用超出余量。
*   **Then：** 看门狗在步边界触发暂停，保存可续跑的 checkpoint，在 `pause_receipt.json` 写入 `reason`。退出游戏后，用同一条 `submit` 续跑。游戏运行期间再提交，预检拒绝。

### CUJ 6：接入一个新模型

*   **Given：** 一个新架构要做 100K 筛选。
*   **When：** 开发者只在 `experiments/<q>/` 里写训练入口脚本、配置和 `experiment.json` 的 `contract.arms`。
*   **Then：** 不改 `src/molgap/` 与 `platforms/`；契约校验在提交前就检查最终权重的命名；`submit` 到 `close` 全流程可用，继承 G10、G11、G7 的收益。

### CUJ 7：IMS 提交与尾部集评测的话术

*   **Given：** 用户在同一条消息里写明 IMS 作业规格并说 `CONFIRM_IMS`；或点名一个终选 checkpoint 做尾部评测。
*   **When：** agent 查 `LIFECYCLE_MAP.md` 的话术表。
*   **Then：** 话术对应固定动作，没有表里没有的路径；IMS 提交前先读 `platforms/REMOTE_HANDOFF.md`；尾部评测只对点名的那一个 checkpoint 运行 `platforms/local/pcqm_tail_holdout_eval.py`。这些规则靠 `agent_infra_bench.py` 验证，不靠代码里的票。

### CUJ 8：接入一个新计算平台

*   **Given：** 要增加 Slurm、Colab 或 SCNet 之外的平台。
*   **When：** 开发者新增一个文件 `platforms/<新平台>/adapter.py`，让它通过共享契约测试，并在 `experiment.json` 的 `platform.name` 里写该平台名。
*   **Then：** `src/molgap/` 零改动；`submit`、`status`、`retrieve` 原样可用。

### CUJ 9：接入一种新实验类型

*   **Given：** 要做的实验不是 PCQM 的 gap 回归（例如另一个性质、另一个指标）。
*   **When：** 开发者在 `contract.task` 里声明目标、指标、选择集、可比性键和规模档。
*   **Then：** 证据包、比较、RML 摄入、vault 刷新只读这些键，不再出现 `gap`、`homo`、`lumo`、`pcqm` 字面量；选择集若落在受保护角色里，校验直接拒绝。

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. 七层确定性工程

| 层 | 做法 | 落点与证据 |
|---|---|---|
| 1 代码形状 | 让非法状态无法表示；复用已有深模块；删掉死代码和互相竞争的旧模式，免得 agent 抄错 | 5 个死函数、过期引用、`sandbox` 退役子命令（阶段 0A、1）；`PROTECTED_ROLES` 三处合一（§4.4） |
| 2 静态分析 | AST 检查 `src/molgap/` 不 import `platforms/` 或 `experiments/`；单词边界的家族名棘轮；死链和死代码检查 | `tests/test_repository_layout.py`（§11）；死链检查已有：同文件 `:154` |
| 3 测试 | 共享的平台适配器契约测试套件；真实流程集成与现场演练 | `tests/test_modular_experiment_cli.py`（§3.3、§4）；pytest 下 `cleanup_tier1_on_closure` 会跳过（`local_storage.py:541-543`），所以关账演练必须断言回收回执 |
| 4 契约 | `experiment.json` 的 `contract` 块；子进程 JSON 适配器契约 | §3、§4 |
| 5 运行时不变量 | 唯一关账顺序（后置条件驱动）；数据级最终权重保护；`PROTECTED_ROLES` 单一来源；有非终态臂时拒绝关账；`should_pause` 钩子加 `pause_receipt.json` | §5、§6、§4.4、§9 |
| 6 反馈回路 | `agent_infra_bench.py` 作为 agent 面文档与 CLI 变更的门（已有，规则见 `AGENTS.md` 的 Infra budget 条） | 每个阶段的验证 |
| 7 最薄的 agent 判断 | 用户话到动作的表；其余都是命令 | `LIFECYCLE_MAP.md`（§10） |

第 4 层的编号是本文自己加的，用来放契约；其余层与作者定稿一致。

### 2. 统一入口：扩展 `experiment_cli.py`

`src/molgap/experiment_cli.py` 已有二十多个子命令（`docs/operations/LIFECYCLE_MAP.md:85` 另列 24 个 `cli` 命令名）。本设计只在它上面新增五个动词，不另建模块：

| 动词 | 作用 | 阶段 |
|---|---|---|
| `whoami` | 一行 JSON：机器 profile、C:/D:/G: 剩余空间、G: 文件系统、GPU 利用率与空闲显存、G7 水位、可接入的适配器名 | 1 |
| `submit` | 校验契约，GPU 预检（仅本地平台），再调适配器 `submit` | 1 |
| `status` | 调适配器 `status`，把各臂状态折成作业状态（纯函数，约 6 行） | 1 |
| `retrieve` | 调适配器 `retrieve`，再生成证据包（§7） | 2 |
| `close` | 按 §5 的唯一顺序执行 | 3 |

所有动词默认只输出**一行**紧凑 JSON，键为 `ok`、`state`、`next`，外加几个数值。完整日志写文件，加 `--verbose` 才打印。没有 `--execute` 时，会修改外部状态的动词只做 dry-run，这与 `platforms/kaggle/experiment_ops.py:3` 的约定一致。`experiment_cli.main` 当前对未捕获异常返回 2（`experiment_cli.py:726`），这里保持不变。

`experiment_cli.py` 是 `src/molgap/` 里的文件，所以它调用平台的方式只能是子进程，与 `local_storage.py:544-547` 的做法相同（命令行拼接路径、`sys.executable`、`capture_output`）。当前 `src/molgap/` 下没有任何 `from platforms` 或 `import experiments` 的语句，§11 的 AST 测试保证它永远如此。

### 3. `experiment.json` 的 `contract` 块

#### 3.1 为什么要改校验器

`experiment.json` 是哈希冻结的（`docs/operations/LIFECYCLE_MAP.md:68`），校验器只认固定字段（`common/spec.py:243`）。所以新增一个键就是一次核心改动，只能做一次，而且必须向后兼容。

校验器的两个硬编码阻止“新模型零核心改动”：臂必须落在 `FAMILIES` 目录里（`common/spec.py:179-181`；`FAMILIES` 在 `src/molgap/experiment_catalog.py`），并且固定了数据集、目标和训练目标（`:189`、`:193`、`:214`）。因此新增一个**可选的** `contract` 块，只对带这个块的规格启用一条更薄的臂校验。不带 `contract` 的规格走原来的路径，规范 JSON 字节不变，已有冻结记录不受影响。

#### 3.2 块的形状

```json
"contract": {
  "task": {
    "task_id": "pcqm_gap",
    "targets": ["gap"],
    "metric": "mae",
    "selection_split": "dev_50k",
    "comparability_key": {"split": "...", "pair_subset": "...", "cutoff": "...", "metric": "mae"},
    "scale_bucket": "500k"
  },
  "submit": {},
  "arms": {
    "<arm_id>": {
      "entry": "experiments/<q>/train_entry.py",
      "config": "experiments/<q>/config.json",
      "outputs": {
        "final_weight": "selected_model.pt",
        "predictions": "development_predictions.pt",
        "metrics": "train_log.jsonl",
        "resume_checkpoint": "last_checkpoint.pt"
      }
    }
  }
}
```

*   `entry` 与 `config` 在**每个臂**上，不在顶层：同一个规格里的臂可以有不同的入口、配置和续跑文件。键集合必须与规格的臂 id 集合完全相同（做法与 `prospective.arms` 的检查一致，`common/spec.py:293`）。
*   `outputs` 的四个文件名沿用现有约定：`selected_model.pt`（`experiment_family_workflow.py:1176` 读它）、`development_predictions.pt`（`experiment_terminal_staging.py:401` 读它）、`train_log.jsonl` 与 `last_checkpoint.pt`（`kaggle_unified.py:405` 的续跑默认值）。
*   `submit` 是**不透明对象**：核心只把它纳入规格哈希，不解释内容；只有 `platforms/<platform.name>/adapter.py` 读它（例如 Kaggle 的 owner、slug、`data_preset`、`wall_cap_hours`、续跑方式，对应 `kaggle_unified.py:451-482` 的清单字段）。这样平台差异不进核心。
*   `task` 省略时，默认值等于 `pcqm_gap`（上例里的取值），所以现有实验不用改。
*   **规格里的目标只有一个来源。** 带 `contract` 的规格，其臂的 `data` 里不得再带 `target`；若出现且与 `contract.task.targets` 不一致，校验拒绝。

#### 3.3 静态检查（提交前就失败，不等关账）

1.  `outputs.final_weight` 的文件名必须含权重角色词 `selected_model`、`best_model`、`ema` 之一，后缀属于 `.pt`、`.pth`、`.ckpt`、`.safetensors`，且不含 `prediction`、`oof`。理由：旧 predictions 也是 `.pt`（`saved_analysis.py:30` 用 `torch.load` 读它），只看后缀会把 predictions 当成权重。这三个词必须是 `reclaim_storage.KEEP_TOKENS` 的子集，由契约测试断言（测试可以 import `platforms/`，AST 边界只约束 `src/molgap/`）。
2.  `contract.task.selection_split` 不得属于 `PROTECTED_ROLES`（§4.4）。比较前用与 `saved_analysis.py:91` 相同的归一化（小写，`-` 换成空格，再用 `_` 连接）。
3.  臂 id 与 `contract.arms` 的键一致；`entry`、`config` 是 `experiments/<q>/` 下的相对路径，走与 `_repo_path` 同样的安全检查（`common/spec.py:150-155`）。

`CKPT_NAMES` 在 `platforms/local/reclaim_storage.py` 里，`src/molgap/` 不能 import 它，也不应再复制一份。所以“`resume_checkpoint` 的默认值属于 `CKPT_NAMES`”只由契约测试断言，不在校验器里重复。

这些检查加上薄臂校验约 30 到 40 行（估算，见 §12），落在 `common/spec.py`。`experiment_spec.py` 只是兼容入口，不需要改动，除非导出名变化。

#### 3.4 三个轴各自的边界（如实说明）

| 轴 | 新增时只动 | 继承 | 边界 |
|---|---|---|---|
| 模型 | `experiments/<q>/` | 同一套 `submit` 到 `close` 流程、同一种证据包、同一种回收 | 只对走 `contract` 通道的实验成立。走家族通道（`FAMILIES`）的新家族仍需要 `experiment_catalog.py` 条目，这是 `AGENTS.md` 已有的“一个 addon 加一个目录条目”规则，不属于本设计 |
| 平台 | `platforms/<新平台>/adapter.py` 一个文件，并通过共享契约测试 | 同上 | 第一次接入要做一次核心改动：把 `common/spec.py:255` 的封闭列表换成 `_identifier` 检查，适配器是否存在改由 `experiment_cli` 查文件 `platforms/<name>/adapter.py` 是否存在（只查文件，不 import，保持 `src` 不依赖 `platforms`）。改完后每个新平台零核心改动 |
| 实验类型 | `contract.task` | 同上 | 新代码（`experiment_cli.py`、`common/spec.py` 里的薄校验、`roles.py`）不出现任务字面量（§11）。家族通道的旧校验仍固定 PCQM（`:189`、`:193`、`:214`），本设计不动它 |

### 4. 子进程 JSON 适配器契约

核心只和一份很小、冻结的契约对话。适配器是 `platforms/<platform>/adapter.py`，由 `experiment_cli` 用 `[sys.executable, <adapter>, <verb>, ...]` 启动，工作目录是当前的**干净** worktree。

#### 4.1 命令行

```text
adapter.py submit   --experiment experiments/<q> --repo-root <worktree> [--execute] [--allow-idle-gpu]
adapter.py status   --experiment experiments/<q> --repo-root <worktree> [--remote]
adapter.py retrieve --experiment experiments/<q> --repo-root <worktree> --destination <dir> [--execute]
```

*   没有 `--execute` 的 `submit`、`retrieve` 只做 dry-run：不联网、不改仓库。
*   `status` 默认只读本地回执；加 `--remote` 才查远端。契约测试不带 `--remote`，所以不需要网络。
*   dry-run 的 `submit` 允许以 `allow_dirty` 暂存（`kaggle_unified.py:468-469`）；`--execute` 永远不允许。真实提交必须在干净的实验 worktree 里，因为 `stage_dual_t4_bundle` 在工作区不干净时拒绝（`kaggle_unified.py:466-469`），而主工作区因 A2 一直是脏的。

#### 4.2 标准输出与退出码

*   标准输出恰好**一行**紧凑 UTF-8 JSON；其余都写标准错误或文件。
*   必有键 `ok`（布尔）、`state`（字符串）、`next`（字符串，下一条该运行的命令，没有则 `""`）。
*   退出码：0 对应 `ok: true`；1 对应 `ok: false` 的业务失败（仍输出 JSON）；2 对应用法错误或被拦截的输入。
*   **核心不用退出码判断暂停。** 暂停只看 `status` 返回的臂状态，该状态由 `pause_receipt.json` 是否存在得出（`kaggle_unified.py:329`、`:586`，`kaggle_pair_runtime.py:128` 都是这么判定的；后者判定暂停的条件是进程返回码为 0 且存在 `pause_receipt.json`）。

现有“退出码 2”的来源有五处，语义各不相同，所以不能把 2 当暂停：`experiment_cli.py:726`（未捕获异常）、`platforms/kaggle/experiment_ops.py:81` 与 `:116`（输入被拦截）、`src/molgap/kaggle_unified.py:206` 与 `:521`（数据集状态或暂存包被改动）、`reclaim_storage.py` 带 `--fail-on-low-disk` 时的磁盘不足（`:505`）。

#### 4.3 各动词的输出

| 动词 | `state` 取值 | 额外键 |
|---|---|---|
| `submit` | `DRY_RUN`、`SUBMITTED`、`BLOCKED`、`RECONCILE` | `job`（不透明字符串或 `null`）、`arms`（臂 id 列表）、`receipt`（仓库相对路径或 `null`） |
| `status` | `RUNNING`、`PAUSED`、`COMPLETE`、`FAILED`、`UNKNOWN`（整体；由各臂折出） | `arms`：`{"<arm>": {"state": ..., "marker": "<相对路径或 null>", "reason": null 或字符串}}`；`reason` 取自 `pause_receipt.json`，取值 `user_pause`、`quota`、`timeout`、`gpu_busy` |
| `retrieve` | `DRY_RUN`、`RETRIEVED`、`PARTIAL`、`BLOCKED` | `root`（取回目录）、`arms`：`{"<arm>": {"files": n, "bytes": n}}` |

`RECONCILE` 对应 Kaggle 现有的 `SUBMIT_UNKNOWN` 和 `PUSH_NEEDS_RECONCILIATION`（`kaggle_unified.py:558`；对账规则见 `kaggle_submission.py` 的 `PHASE_NEXT`）：适配器不得重试，要先让用户或 agent 对账。作业状态由核心用纯函数折出，优先级从高到低：任一臂 `UNKNOWN` 则 `UNKNOWN`；任一臂 `RUNNING` 则 `RUNNING`；任一臂 `PAUSED` 则 `PAUSED`；全部 `COMPLETE` 或 `FAILED` 则 `TERMINAL`。

#### 4.4 三个适配器，以及单点的 `PROTECTED_ROLES`

*   **kaggle：** `submit` 转调 `experiment_ops.py stage` 与 `submit`；`status` 读 `push_receipt.json`、取回后的 `PAUSED.json`、`pause_receipt.json`、`completion.json`（`summarize_retrieved_tree`，`kaggle_unified.py:577`）；`retrieve` 转调 `experiment_ops.py retrieve`，底层仍是 `retrieve_family_outputs.py`。
*   **ims：** 转调 `platforms/ims/v4_submit/submit_from_windows.py`（`--repo`、`--spec`、`--payload`；`--status`、`--retrieve-to`、`--resume`，见 `:176-183`）。因为它在**干净的实验 worktree** 里运行，worktree 只有已提交的文件，所以自动使用基线里的 `v4_submit/`，不会读到 A2 的未提交改动。这就是 IMS 的版本固定方式。A2 合入前，IMS 的 `submit --execute` 不做现场演练，只做 dry-run。该脚本没有 dry-run 开关，也不能改（A2 文件），所以适配器的 dry-run 只校验输入文件并回显将要执行的命令，不启动脚本。
*   **local：** 转调 `platforms/local/train.py`（10 行，转给 `molgap.local_training.main`）。本地结果已经在本机，所以 `retrieve` 只返回路径。

**共享契约测试套件。** 在 `tests/test_modular_experiment_cli.py` 里，用 `parametrize` 遍历 `platforms/*/adapter.py`，对每个适配器跑同一组检查：单行 JSON；必有键；`state` 在枚举内；退出码与 `ok` 一致；dry-run 不改仓库；两次 dry-run 的输出相同；`retrieve` 的计划里没有任何路径含受保护角色。新平台只要新增适配器文件并通过这组检查即可。不新增测试文件。

**受保护角色单点化。** 现在受保护角色有三份拷贝：`saved_analysis.py:18`（`frozenset`，三项）、`experiment_terminal_staging.py:25`（有序元组，三项）、`research_memory/roles.py:57-58`（字面量集合）。三处合一，但**不能**简单地让它们都变成四项，因为 `experiment_terminal_staging.py:166` 要求数据打开记录里的清单标志恰好是 `{role + "_role_read"}` 对这三项的集合，加第四项会把所有已有记录判成 `unattributable_dataset_manifest`。做法：在 `src/molgap/research_memory/roles.py`（已有，85 行，不 import numpy）里定义

```python
TERMINAL_AUDIT_ROLES = ("official_validation", "test_dev", "test_challenge")  # 冻结的清单标志模式
PROTECTED_ROLES = (*TERMINAL_AUDIT_ROLES, "tail_holdout_v1")                    # 有序元组
```

`saved_analysis.py` 导入 `PROTECTED_ROLES`（分析标签拒绝加上 `tail_holdout_v1`）；`experiment_terminal_staging.py` 导入 `TERMINAL_AUDIT_ROLES`；`roles.py:57-58` 改用 `TERMINAL_AUDIT_ROLES`。三个调用点原来的定义各被一行导入替换，净增来自 `roles.py` 新增的 2 行（估算）。有序元组也消除了 `frozenset` 的迭代顺序依赖（`experiment_terminal_staging.py:106`、`:119`、`:273`、`:306` 都在迭代）。`saved_analysis.run` 已有的调用方是三处：`experiment_terminal_staging.py:393`（传 `role_id="internal_development"`，见 `:384`）、`research_memory/cli.py:151`（用户传 `--role-id`）、`tests/test_research_memory.py:960`；本设计新增的证据包是第四处。没有调用方合法地传 `tail_holdout_v1`。

两个连带修改：`docs/operations/RML_INTERFACES.md:48` 写着 `analyze` 拒绝三个角色，要改成四个；`platforms/local/agent_infra_bench.py:50`（`EXPECTED_PROTECTED_ROLES`）与 `:455`（`refused_3_roles`）也要同步，否则 T3 任务会把正确答案判错。

**这一步的作用要说清楚。** `tail_holdout_v1` 是训练集最后 128,606 行（见 `AGENTS.md`），不是单独的数据分片。把它加进 `PROTECTED_ROLES` 只会拦住分析命令的角色标签，不能阻止有人直接读那些行。真正拦读的是 `AGENTS.md` 的规则、`pcqm_tail_holdout_eval.py` 的单一入口，以及 §4.4 契约测试里“`retrieve` 的计划不含 `tail_holdout*` 路径”的检查。

### 5. 唯一的关账顺序

这是全文唯一的关账顺序，其他章节只引用这里。

**前置条件**（`close` 在任何一步之前检查，不满足就拒绝，并在 `next` 里说明缺什么）：

1.  **所有臂都已终态。** 适配器 `status` 显示每个臂是 `COMPLETE` 或 `FAILED`（`FAILED` 必须已取回失败证据）。有 `RUNNING`、`PAUSED`、`UNKNOWN` 的臂时拒绝关账。单臂续跑策略：Dual-T4 的两个臂在同一个 kernel 里（`kaggle_unified.py:454-456`），暂停后只续一个臂就是一次单臂重提交，需要显式 `--allow-idle-gpu`；要关账就必须先续到终态。
2.  **最终权重保护已在。** 每个臂的输出里至少有一个文件名含权重角色词的权重文件；契约通道的臂还要存在其 `outputs.final_weight` 声明的那个文件（§6）。
3.  **终态输入已就绪。** 家族通道由 `accept_run.py --closure-input` 生成 `terminal.json`；契约通道没有 `input_binding.json`，走已有的 `rml legacy-terminal`（Kaggle 配对运行由 `pair.py close` 代为调用；`LIFECYCLE_MAP.md`：从评审过的决定文件生成 `terminal.json`）。
4.  **裁决已定。** `KEEP`、`STOP` 或 `INCONCLUSIVE`。`INCONCLUSIVE` 默认拒绝，只有用户话术明确路由到 `archive`、并带 `--no-reclaim` 时才继续（见步骤 2、3）。`判负` 等于 `STOP`，不是一个独立状态。

**步骤 1：RML 终态。** 运行 `rml terminal-pipeline`。注意这一步**已经**会刷新 vault 和执行一次全量回收清扫：`terminal_wiring.py:656` → `pipeline.py:66` → `pipeline.py:43-45`（`refresh_vault`、`cleanup_tier1_on_closure`）→ `local_storage.py:545-551`（`reclaim_storage.py --auto-closed --execute`）。所以**不再单列**“刷新 vault”步骤。如果需要延后回收，唯一的开关是环境变量 `MOLGAP_CLOSURE_CLEAN_TIER1=0`（它在 `local_storage.py:536` 就返回，同时禁用回收子进程和清扫）；只设 `MOLGAP_CLOSURE_RECLAIM=0` 会留下 `:549` 的清扫。因为这一步已可能删文件，所以前置条件 2 必须先成立。

**步骤 2：Git。**
*   把 RML 记录和 `CURRENT_STATE.md` 提交（`KEEP` 时 `CURRENT_STATE.md` 必须提到该实验名或其轨迹 id，否则关账闸会拒绝，见 `gate_git`，`close_experiment_gate.py:73-95`；这一行文字由 agent 写，`close` 只检查它在不在）。
*   `KEEP` 合并到 `molgap-desktop`，`STOP` 合并到 `archive`，`INCONCLUSIVE` 也合并到 `archive`（路由规则见 [BRANCHES.md](../../BRANCHES.md) 与 `AGENTS.md` 的 Branches 条）。合并冲突不自动解决，`state` 返回 `MERGE_CONFLICT` 后停止。
*   移除 worktree 前，先 `git status --ignored --porcelain` 列出被忽略的文件，按 [LOCAL_STORAGE_RETIREMENT.md](../operations/LOCAL_STORAGE_RETIREMENT.md) 的“Keep and retrieve by question”逐项确认；不用 `--force`。装入的 git 版本对被忽略文件的行为，在阶段 3 演练时用真实 worktree 验证一次。

**步骤 3：关账闸。** 运行 `close_experiment_gate.py --experiment experiments/<q> --verdict <V> --require-merged`（`KEEP`）或 `--require-archived`（`STOP`、`INCONCLUSIVE`）`--branch <b> --allow-dirty-paths <A2 路径> --json`。**不带** `--refresh-vault`，因为步骤 1 已刷新过。`INCONCLUSIVE` 额外带 `--no-reclaim`（`LIFECYCLE_MAP.md:49`），保留续跑文件。
*   `--allow-dirty-paths` 是按**前缀**匹配的（`close_experiment_gate.py:76`），传入 A2 的 8 个完整路径。这 8 个路径记在阶段 0A 的基线回执里，并附每个文件的 sha256；`close` 只在文件内容仍与回执一致时才放行该路径。A2 合入提交后，路径变干净，这一行例外自然失效。
*   **分开断言两件事。** `ok == true`（关账闸通过），**并且**回收状态单独检查。闸在回收失败时仍返回 0（`close_experiment_gate.py:150-162`、`:176`），只在输出里写 `reclaim.status == "FAILED"` 或 `low_disk_warning`，所以不能只看退出码。回收失败不回滚关账，但 `state` 要写成 `CLOSED_RECLAIM_FAILED`，`next` 给出 `reclaim_storage.py --auto-closed --include-host-caches --execute` 的预览命令。

**步骤 4：只推送。**
*   推送前校验 `origin/<目标分支>..HEAD` 的差异（用 `git diff --name-status --no-renames`，避免重命名行破坏路径切片）：所有路径必须在 `experiments/<q>/`、`research_memory/`、`CURRENT_STATE.md` 之内；后缀不得属于 `.pt`、`.pth`、`.ckpt`、`.safetensors`、`.npz`、`.npy`、`.pkl`、`.parquet`（与 `experiment_cli.py:342` 的 `import-closure` 用同一份后缀表）；单文件不超过 2 MB。有违规就拒绝推送，列出违规路径。
*   只用普通 `git push`，从不 force。离线或非快进时返回 `PUSH_PENDING`，让用户或 agent 重跑 `close`；没有推送队列。重试只发生在 `close` 里，`whoami`、`status` 这类只读动词从不推送。
*   白名单以外的推送需要用户说 `PUSH_OK`（§10）。

**重跑与自愈。** `close` 重跑时逐项检查真实的后置条件，已成立的跳过：`trajectory_index.json` 里该实验有已终态的记录（`close_experiment_gate.py:58-71` 的检查）；提交已在目标分支上可达；worktree 已不存在；`origin/<目标分支>..HEAD` 为空。不依赖日志里的 `DONE`。

**回收发生在哪里。** 步骤 1（清扫所有已关账实验的可再生文件）和步骤 3（本实验）；两处都只删可再生文件，不删带保护名的权重和 predictions。

### 6. 数据级最终权重保护

保护写在数据里，不写在调用方，因为关账闸固定带 `--execute` 调回收（`close_experiment_gate.py:152-157`），而且至少有四条路径绕过任何调用方检查：手动关账（`AGENTS.md` 的 Closure gate 条）、阶段 0B 的 `--auto-closed --include-host-caches --execute`、G7 超线后的自动响应、步骤 1 的清扫。

1.  **写入时分类。** 契约通道里，`contract.arms[*].outputs` 在提交前声明四种角色（§3.2）。`final_weight` 必须带权重角色词（§3.3），所以回收器按名字就认得它；`resume_checkpoint` 属于 `CKPT_NAMES`，关账后可回收；`predictions` 带 `prediction` 词，永远受保护。家族通道本来就产出 `selected_model.pt`。
2.  **关账前检查。** 前置条件 2 保证：没有带保护名的最终权重，就不进入步骤 1。
3.  **一次性回填（阶段 0B 之前）。** 已关账实验里，凡是最终权重只有 `CKPT_NAMES` 里的名字的，先回填。脚本放在 `platforms/local/backfill_final_weights.py`，用后即删（脚本和回执随基线 tag 归档）：
    *   遍历 `reclaim_storage._closed_experiment_slugs` 给出的已关账实验的臂输出目录；
    *   只在**已关账记录里有明确的选择声明**（RML 终态或 trace 里的“被选中状态”指向该 checkpoint，且 sha256 与文件一致）时才回填；声明缺失或与文件摘要不符的，一律进保留清单（`hold`），不复制；
    *   回填方式是**真实复制**（`shutil.copy2` 到临时名，核对 sha256，`os.replace` 原子改名）到 `selected_model.pt`，不做硬链接。原 `last.pt` 保留，等回收器照常删除；净字节不变；
    *   每个实验写一条回执，保留清单与回执放在 `D:/molgap-artifacts/retirement/`（在 `NEVER_TOUCH_TOP_DIRS` 内，`reclaim_storage.py:59-63`），保留清单里的实验在 0B 里整个跳过，失败即停（fail closed）。
    *   不用硬链接：`LOCAL_STORAGE_RETIREMENT.md:19-20` 明说硬链接不是独立备份；原地 `torch.save` 写回 `last.pt` 会连带改写 `selected_model.pt`；把“最后一次评估的检查点”命名为 `selected_model` 会伪造选择。
4.  `ema` 是子串匹配，所以任何名字含 `ema` 的文件（例如 `schema.json`）都会被保护。这是偏安全的过保护，接受它。

### 7. 证据包

建立在 `experiment_cli diagnose` 与 `saved_analysis.run` 上，不写新的分析代码。它沿用 `draft_closure` 的做法（`experiment_terminal_staging.py:382-419`）：

*   **输入文件：** 每个臂输出目录里的 `development_predictions.pt`（`:401`）。这是 torch 文件，含 `source_idx`、`target_eV`、`prediction_eV`，`load_aligned` 用 `torch.load` 读它（`saved_analysis.py:23-46`）。注意：`.npz` 不能交给 `load_aligned`。
*   **`op`：** `"summary"`（`saved_analysis.OPS` 之一，`:19`），调用形式 `run("summary", {arm_id: path}, role_id="internal_development", pairs=[(候选臂, 参考臂)])`，与 `:406` 一致。`role_id` 字面量是 `"internal_development"`（`draft_closure` 的默认值，`:384`），它不在 `PROTECTED_ROLES` 里。
*   **配对差：** `summary` 的 `pairs` 返回候选对参考的差和置信区间（`:414-416` 用到 `delta`、`ci95`）。
*   **曲线、误差分布、墙钟：** 来自 `experiment_cli diagnose --run-id ...` 的摘要（`experiment_cli.py:298-327`、`_acceptance_summary`）和 `summarize_retrieved_tree`（`kaggle_unified.py:577`，已有日志摘要 `_log_summary`）。完整曲线以文件指针（路径加 sha256）给出，不内联。
*   **对照 RML：** 取 `rml lookup --compact`（`research_memory/cli.py:45`）打印的前 5 行，不重排。`lookup` 没有按可比性键过滤的参数，所以这些行在包里标注 `comparable: unchecked`（见 Open Questions）。
*   **写入：** `experiment_cli` 自己写 `experiments/<q>/evidence_pack.json`，用 `draft_closure` 同款的 `publish_immutable_bytes(repo_local_path(...))`（`:409`）。**不能**用 `saved_analysis.write_output`，它拒绝写到 `experiments/`（`saved_analysis.py:126`）。目录名避开 `roles`、`costs`、`handoff`（RML 发现会把它们当记录，`:390`）。
*   **受保护路径检查（具体）：** 打包前，对每个输入路径的每个组成部分做大小写不敏感比较：命中 `PROTECTED_ROLES` 的任一项，或以 `tail_holdout`、`official_valid` 开头，就拒绝并报错。这是按名字的检查，不是内容检查，边界见 §4.4 末段。
*   **单臂与双臂：** `load_aligned` 要求至少两个文件，且行集和目标完全一致（`saved_analysis.py:44-46`）。所以配对差是**跨臂**的（候选对参考）。只有一个臂（`--allow-idle-gpu`）或两臂行集不一致时，包里 `pairs` 为 `null` 并写明原因，只保留标量指标和 RML 对照。
*   **字段（一行摘要加文件指针）：** `pack`（整数，版本 1）、`arms`（各臂状态、墙钟、最佳 dev MAE、曲线指针）、`pairs`、`rml_baselines`、`protected_paths_checked`（整数）。包的版本用整数，**不要**写成 `molgap-...-v1` 这种字符串：`infra_budget.py:12,34` 统计这类字符串，上限 93，已经顶格。同理，新代码里不要新增 `hashlib` 导入（上限 `src_hashlib_files` 50），文件摘要用已有的 `research_memory/paths.py` 里的 `file_digest`。

### 8. 磁盘：分类、回收、条件冷归档

#### 8.1 固定与动态

固定 27.13 GB（`D:/molgap-data` 20.58、`.venv` 6.05、`.git` 0.50）不动；动态约 88.29 GB 是 G7 的统计对象。

#### 8.2 阶段 0B：用已有命令清盘，并产出字节分类

0B 不写新代码（回填脚本是一次性的，见 §6），顺序是：回填；移除已关账 worktree；回收可再生产物；清理仓库内被忽略的文件；列出 cleanup-retained；输出前后字节分类。细节见 §Detailed Implementation Plan。

0B 的输出是一张**字节分类表**：可再生、不可再生权重、predictions、遗留保留（`D:/molgap-cleanup-retained-20261017`）。这张表决定后面还要不要做冷归档。

0B 现有的证据说明需求可能很小：`LOCAL_STORAGE_RETIREMENT.md:150` 记录 29 个冷拷贝文件共 31,605,413 字节，`:158` 另有一个 801,959 字节的文件；`params_max` 15M 参数的 fp32 权重约 60 MB。但这是旧证据，不能替代 0B 的实测。

#### 8.3 条件冷归档（阶段 4）

**推迟是排序，不是“完全不做”。** 触发规则：0B 完成后，且阶段 3 的自动回收已运行过至少一个关账周期，若

不可再生权重 + predictions + 遗留保留 > 稳态上限（默认 20 GB，记入 `LOCAL_STORAGE_RETIREMENT.md`）

才实现冷归档；否则永不实现，把上限实测值记下即可。

冷归档的规则只有一份：

*   **远端核验在先，本地删除在后。** 这是 `LOCAL_STORAGE_RETIREMENT.md:12`“Never discard the sole copy”的要求，也是概念简报锁定的决定。已有的核验通道是 `kaggle_unified.upload_private_dataset`（`:181-239`）：它在上传后逐个核对远端路径和大小，返回 `READY_VERIFIED`（`:235`），已由 `experiment_ops.py upload-dataset` 暴露。它的容量和单文件上限尚未核实（见 Open Questions）。若这些限制不够，才考虑别的已批准的远端核验后端。
*   **DriveFS 加 7 天墓碑期只作降级**，且必须先由作者明确批准并记录；在此之前不得实现。DriveFS 的回读只证明本地同步缓存里有文件，不证明云端有，所以它不是远端核验。
*   **同一时间只允许一个批次**处于未完成状态。远端核验通道下，核验通过即可释放本地空间，没有最短日历时间；DriveFS 降级下，最短日历时间是一批写入加 7 天墓碑期。
*   **受保护模型（唯一定义）：** `CURRENT_STATE.md` 当前推荐的模型，加上 RML 里状态为 `KEEP` 的集成决策的全部成员。参考基线和 predictions 永不归档。排名只用 RML 记录里的内部 dev 指标；**禁止**读取 `D:/molgap-artifacts/tail_holdout_master_leaderboard.json`（用尾部集排名就是用它选型）。排名字段在阶段 4 的详细设计里按 RML 记录的实际字段命名，现在不预先编造。
*   **水位与拒写线：** 复用 `TIER1_LOW_DISK_WARN_GB`（`local_storage.py:32`），不另设 30 GB 常量。
*   **留存记录：** 写进 `LOCAL_STORAGE_RETIREMENT.md` 的新小节，不改 `LOCAL_RETIREMENT_INDEX.json`（它是固定的 v1 记录 `molgap-local-retirement-index-v1`）。
*   **`D:/molgap-cleanup-retained-20261017`：** 不进入排名（排名只看 RML 记录）。0B 结束时按字节分类处理：可再生的，经用户同意后回收；不可再生的，是唯一副本，受 `LOCAL_STORAGE_RETIREMENT.md:12` 约束，保留，直到上面的条件冷归档以远端核验方式处理它。
*   **清除触发。** 没有常驻进程，所以清除检查随 `whoami` 和 `close` 入口执行。

### 9. 本地 GPU 预检与训练进程内看门狗

**提交前预检**只在提交那一刻查一次：`nvidia-smi --query-gpu=utilization.gpu,memory.free`。利用率 ≥ 50% 或空闲显存 < 4.5 GiB 就拒绝（作者已锁定）。不做全屏窗口检测：判定“前台窗口尺寸等于屏幕尺寸”对无边框游戏是否可靠没有证据，外部显存占用已经能覆盖游戏。

**训练中看门狗**是传给已有钩子的一个可调用对象，不是新机制：

*   `FamilySession.run(*, should_pause=None)`（`src/molgap/training/session.py:480`）已有；循环在每次已确认的更新后调用它（`training/core.py:113`、`family_training_runner.py:1031-1040`）。看门狗并入 `family_training_runner.py` 里的 `should_pause`（`:1031`），只对 `context.platform == "local"` 启用。
*   **不沿用提交阈值**：训练进程自己会把利用率拉满，所以训练中不看利用率，只看**外部显存占用**。
*   **外部占用的定义：** `external = (total − free) − torch.cuda.memory_reserved()`，其中 `total, free = torch.cuda.mem_get_info()`。`memory_reserved()` 不含 CUDA 上下文和桌面窗口管理器（DWM）占用（桌面空闲约 1,641 MiB，见概念简报），所以要在启动后第一次检查时记下 `baseline_external`，以后比较 `external − baseline_external`。不用 `nvidia-smi` 逐进程显存，因为 Windows WDDM 下它经常显示 `N/A`。
*   **常量（初值，阶段 2 演练校准）：** `check_interval_steps = 100`；余量 `margin = 1024 MiB`；连续两次超过才触发（去抖）。总显存不写死，运行时从 `mem_get_info()` 读；RTX 5060 的 8 GiB（概念简报记作 8,151 MiB）只在文档里作为例子。检查开销小于训练时间的 1% 是**目标**，以演练实测为准。
*   **触发后：** 在步边界保存可续跑的 checkpoint，并在 `pause_receipt.json` 里写入 `reason: "gpu_busy"`。改动落在 `family_training_runner.py:1052-1054` 那个 `atomic_json` 字典里，加一个 `reason` 字段；`reason` 在 `should_pause` 闭包里记录（`user_pause`、`quota`、`timeout`、`gpu_busy`）。判定“暂停”只看这个文件（§4.2）。

### 10. 用户话到动作的表

写在 `docs/operations/LIFECYCLE_MAP.md` 现有的 “What a person decides” 一节里（`:58-75`），不新建文档（`docs_operations_files` 已是 31/31）。`AGENTS.md` 的 Role 表加一行指针。表本身不超过 7 行：

| 用户原话 | 动作 |
|---|---|
| `GO`、“去做吧” | 对已提交的 `experiments/<q>` 运行 `submit --execute`（Kaggle 或本地） |
| `CONFIRM_IMS`，且同一条消息写明作业规格 | 先读 `platforms/REMOTE_HANDOFF.md`，再对 IMS 运行 `submit --execute`，规格与消息一致 |
| `PUSH_OK` | 做一次白名单以外的推送，只此一次 |
| `TAIL_EVAL <checkpoint>` | 只对这一个 checkpoint 运行 `platforms/local/pcqm_tail_holdout_eval.py` |
| 裁决 `KEEP` 或 `STOP` | `close --verdict KEEP` 或 `STOP` |
| 裁决 `INCONCLUSIVE` 且要求路由到 archive | `close --verdict INCONCLUSIVE --route archive`（带 `--no-reclaim`） |

IMS 的二次确认和尾部集的一次一个 checkpoint 是不可放宽的红线，但它们由规则层执行，不是代码级的票。没有票，因为 agent 自己写的票约束不了 agent。残余风险在 Risks & Mitigations 里记录，并用 `agent_infra_bench.py` 的任务验证。

### 11. 静态检查与棘轮

都加进已有的 `tests/test_repository_layout.py`，不新增测试文件（`test_files` 已是 126/126）。

1.  **AST 边界：** 遍历 `src/molgap/**/*.py` 的语法树，任何 `import` 或 `from ... import` 的顶层模块是 `platforms` 或 `experiments`，测试失败。起草时实测为 0 处（`src/molgap` 下没有这类导入），所以测试从第一天起就是绿的。
2.  **家族名棘轮：**
    *   正则 `\b(gptrans|demol|tgt|sswl|ppgn|grit|cutlass|k1)\b`，区分大小写；
    *   范围：`src/molgap/**/*.py`，不含 JSON（`src/molgap/manifests/*.json` 里的模型 id 不统计）；
    *   单位：**命中的行数**；
    *   等价命令（ripgrep）：`rg -c "\b(gptrans|demol|tgt|sswl|ppgn|grit|cutlass|k1)\b" src/molgap -g "*.py"`，把各文件计数相加；
    *   起草时实测：40 行，分布在 18 个文件（工作区状态）。此前文稿里的 134 无法复现，已作废。基线 tag 上重新实测，写进测试的上限；之后只减不增。
3.  **新编排代码零命中：** `experiment_cli.py`、`experiment_spec.py`、`research_memory/roles.py`、`common/spec.py` 里，家族名正则的命中数必须为 0；前三个文件里，任务字面量正则 `\b(pcqm|homo|lumo|gap)\b` 与 `pcqm4mv2` 也必须为 0。起草时实测，这三个文件的任务字面量命中确为 0。`common/spec.py` 的任务字面量命中不为 0（`:189`、`:193`、`:214`），是家族通道的旧校验，不在零命中范围内。
4.  **死链：** 已有 `tests/test_repository_layout.py:154`（反引号路径）和 `tests/test_documentation_navigation.py`（Markdown 链接）。
5.  **死代码：** 判定“没有活跃引用”的命令是 `rg -w "<函数名>" src tests platforms production docs skills`，排除 `platforms/_records` 与 `experiments/_closed`。

### 12. 预算规则的落地

唯一规则见 G6。落地方式：每个阶段合入前运行 `platforms/local/infra_budget.py`；把 `INFRA_BUDGET.json` 的上限改成实测值（`close_experiment_gate.py:122` 的提示明确说不要自己改上限，所以“下调到实测值”由合入提交完成，“上调”必须先有作者批准）。注意几个会被新代码触发的计数口径（`platforms/local/infra_budget.py:12,20-34`）：

*   `research_memory_lines`（上限 6054）：`roles.py` 在这个目录里，它的改动同时计入 `src_py_lines` 和这一项；
*   `src_hashlib_files`（上限 50）：不新增含 `hashlib` 的文件；
*   `format_version_strings`（上限 93）：不新增 `molgap-...-vN` 形式的字符串；
*   `docs_operations_files`（31）和 `docs_operations_lines`（5486）：契约说明放进已有的 `MODULAR_EXPERIMENT_RUNTIME.md`（该页自称“owns the extension interfaces”，`:3`），新增行数要用同一提交里删掉的过期行抵消。

--------------------------------------------------------------------------------

## Open Questions

已关闭：此前的 OQ1（净负增长缺口）由 G6 的单一规则和下面的预算表处理；OQ2（仓库 13.8 GB 的构成）和 OQ4（A2 与 TGT worktree 零引用）已在起草期实测。仍未决的只有：

*   **OQ1 契约通道的 RML 终态输入。** 契约通道没有 `input_binding.json`，设计让它走已有的 `rml legacy-terminal`（`LIFECYCLE_MAP.md:84`）。该路径产出的记录能否通过 `gate_rml`（`close_experiment_gate.py:58-71`，要求 `trajectory_index.json` 里有已终态的记录）？阶段 3 的演练要验证。
*   **OQ2 RML 卡片能否按可比性键过滤。** `rml lookup` 只有 `--mechanism`、`--term`、`--failure-mode`、`--family` 过滤（`research_memory/cli.py:46-51`）。若卡片不带该键，证据包里的对照行只能标 `comparable: unchecked`。阶段 2 核对卡片字段。
*   **OQ3 远端核验后端的容量。** `upload_private_dataset` 的账号容量和单文件上限没有核实。只在阶段 4 触发条件成立时才需要回答。
*   **OQ4 vault 全量重建耗时。** 步骤 1 已刷新 vault，`refresh_vault.py` 没有参数，每次全量重建，耗时未实测。验收段预算 78 秒，其中 `rml check --frozen` 占 19.23 秒下限。阶段 0A 实测；若放不进预算，唯一的办法是给 vault 树里的 `refresh_vault.py` 加单实验增量刷新。它在仓库之外（`D:/molgap-artifacts/molgap-vault/_scripts/`），改它需要用户同意。
*   **OQ5 看门狗常量。** `check_interval_steps`、`margin`、去抖次数的初值在 RTX 5060 上的误报率，阶段 2 演练校准。
*   **OQ6 IMS 现场演练的时间。** 取决于同伴何时提交 A2；在此之前 IMS 只做 dry-run。

--------------------------------------------------------------------------------

## Alternatives Considered

每个方案给出一句具体的代价。

| 方案 | 优点 | 具体代价 | 结论 |
|---|---|---|---|
| 推迟整个插件层，等第二个真实实例 | 前期不写新代码 | 新模型破坏基建已发生多次，每次重写的成本高于一个 JSON 块加一条检查 | 不采用 |
| 动态注册表或运行时自动发现 | 放进目录即可发现 | 在核心里多一层间接，且 `MODULAR_EXPERIMENT_RUNTIME.md:17` 已规定“不建竞争的注册表”；静态的 `contract` 块解决同样的问题 | 不采用 |
| `PlatformAdapter` Python `Protocol` 加 `molgap.lab:<Name>` | 类型检查更强 | `src/molgap/` 必须 import `platforms/`，违反 `ARCHITECTURE.md:11`（共享逻辑在 `src`、包装器保持薄）和 §11 的 AST 边界；换成子进程契约后，新平台不改核心 | 不采用 |
| 新建 `molgap.lab` 模块和 `model.json`、`manifests/tasks|platforms/` | 命名干净 | 与已有的 `experiment_cli.py` 和 `experiment.json` 重复；多一个 `src` 文件；`pcqm_gap` 是唯一任务，清单是推测性的 | 不采用，改为扩展已有文件 |
| 授权票加七个外部开关 | 看似可审计 | agent 自己写票，约束不了 agent；开关文件在未版本化的目录里；已有命令本来就默认 dry-run、要 `--execute` | 不采用，改为话术表 |
| 逐臂 `state.json`、关账日志、推送队列、水位缓存 | 状态集中 | `state.json` 落在白名单目录里会弄脏工作区并挡住 `stage_dual_t4_bundle`；顶层目录的修改时间不随嵌套写入变化，缓存不可靠；真实后置条件已足够 | 不采用 |
| 删除 `retrieve_family_outputs.py`，把 `_retrieve_kernel` 搬进 `kaggle_unified.py` | 少一个脚本 | 把约 776 行从不计预算的 `platforms/` 搬进 `src_py_lines`（已顶格 43,354）；它还有十多处活跃引用 | 不采用 |
| 完全不做冷归档 | 不需要这套机制 | 若 0B 之后不可再生文件仍超过稳态上限，D: 会再次写满 | 改为有条件：0B 实测后才决定 |
| 只用 DriveFS 复制加 7 天墓碑 | 实现最简单 | 回读只证明本地同步缓存里有，不证明云端有；与 `LOCAL_STORAGE_RETIREMENT.md:12` 和概念简报锁定的决定相冲突 | 只作降级，须作者批准并记录 |
| 自装 `rclone` 或用 agy 内置的 `gdrive` 技能 | 能回读远端校验和 | 多一个外部依赖和一份约 7 天过期的 OAuth 令牌；agy 技能指向某次会话的临时外壳，冷启动 agent 无法稳定调用 | 不采用 |
| dev MAE 达到阈值就自动评尾部集 | 免人工 | 触发阈值来自 dev 集，等于让尾部集参与选型，违反 `AGENTS.md` | 不采用 |
| 常驻守护进程监控显存 | 能实时发现冲突 | 违反 V5 “不设心跳和轮询”（`AGENTS.md` 的 Desktop Offline 节） | 不采用，改为进程内看门狗 |
| 训练中沿用提交阈值（利用率 ≥ 50%） | 与提交规则一致 | 训练进程自己会拉满利用率，第一次检查就误判退出 | 不采用，训练中只测外部显存 |
| 一条非事务命令包办关账 | 代码最短 | 中途失败留下半关账状态 | 不采用，改为后置条件驱动、可重跑 |
| 关账推送用 `git add -A` | 不用维护白名单 | 会把 A2 的未提交文件、临时文件、大文件一起带进提交 | 不采用 |
| 预先把预算上限抬高 3% | 新增代码有缓冲 | 预先放松削弱约束，不再主动清理死代码 | 不采用，改为 G6 的单一规则 |
| 把编排逻辑放进 `platforms/local/` 绕开 `src` 预算 | 预算报表好看 | 违反“共享逻辑在 `src/molgap/`”，编排散在薄包装里 | 不采用；适配器只做平台包装 |
| 修改关账闸，让它默认不回收 | 系统里只剩一个删除入口 | 要改同伴的文件和 `LIFECYCLE_MAP.md:49`；同伴改回来会再次冲突 | 不采用，改为数据级保护 |
| 带 `--no-reclaim` 调闸，再自己回收 | 删除能放到最后 | 步骤 1 的清扫已经会删，这样做仍有两种删除时机；手动运行闸和经 `close` 运行行为会不同 | 不采用 |
| 用硬链接做最终权重别名 | 不占额外空间 | 硬链接不是独立备份（`LOCAL_STORAGE_RETIREMENT.md:19-20`）；原地写 `last.pt` 会连带改写别名 | 不采用，改为真实复制 |
| 60 GB 水位把固定数据集和 `.venv` 也算进去 | 口径最简单 | 留给动态产物的空间只剩约 33 GB，水位会持续超线 | 不采用 |
| 60 GB 水位只统计 `D:/molgap-artifacts` | 只扫一个目录 | worktree、cleanup-retained、仓库内 `platforms/` 与 `experiments/` 约 10.8 GB 看不到 | 不采用 |
| 阶段 0A 把 A2 也提交，或把 A1 也留在工作区 | 前者不用维护脏路径例外；后者不替同伴做决定 | 前者把同伴还没审的 IMS 改动固定进回滚原点；后者让关账闸和 `reclaim_storage.py` 不在基线里 | 不采用；A1 进基线，A2 留在工作区 |

--------------------------------------------------------------------------------

## Non-Functional Requirements

### 安全与防泄漏

*   **尾部集。** `tail_holdout_v1` 只由用户点名一个 checkpoint 触发。证据包、排名、冷归档的代码路径不读尾部集的数据或排行榜。
*   **受保护角色。** `PROTECTED_ROLES` 单点定义（§4.4）。证据包经 `saved_analysis.run` 计算，保留其已有的拒绝检查。
*   **IMS。** 提交前先读 `platforms/REMOTE_HANDOFF.md`，只在 `/lustre/home/users/sm2/chou/` 下操作；二次确认由规则层执行。
*   **推送。** 只推白名单路径，单文件不超过 2 MB，不用 `-A`，不 force，非快进时停下。
*   **删除。**
    *   可再生文件：只由回收器删除，发生在 §5 的步骤 1 和步骤 3。
    *   不可再生权重：不由本设计删除；有条件的冷归档须先远端核验（§8.3）。
    *   predictions：永不删除。

### 性能（三个 10 倍目标，都需实测）

| 目标 | 机制 | 怎么判定 |
|---|---|---|
| 本地胶水提速 | 一个动词替代一组命令；取回时并行下载（`experiment_ops.py retrieve --workers`，默认 3）；vault 只刷新一次（步骤 1，闸里不再刷新）；执行器自己不重复跑 `rml check --frozen`，只依赖闸里的 `gate_rml` | 阶段 0A 实测提交、取回加证据包、关账三段墙钟；之后每个阶段都不能比它慢。下限：`rml check --frozen` 19.23 秒，加 `validate_vault.py`、导航 pytest、`infra_budget.py` 的串行检查。提交段的分项（暂存时的导入检查、续跑数据集上传、推送）还没有实测，阶段 1 演练测出后锁定绝对数字，若合计超过 2 分钟，目标按实测分项重定并经作者确认 |
| 动态磁盘 | 写入时分类；关账后自动回收可再生文件；关账时移除 worktree；0B 即刻回收；有条件的远端核验冷归档 | G7 统计值；0B 后的稳态上限；目标 10 到 20 GB 或实测上限 |
| agent token | 一行 JSON 带 `next`；动词合并；`whoami` 一次给全；`rml lookup --compact` 窄查询；话术表很薄 | `agent_infra_bench.py` 实测；若现有任务集不覆盖“提交到关账”，阶段 1 在该脚本里加一个任务（该文件在 `platforms/local/`，不计入 `src` 预算）。会话开头固定加载的 `AGENTS.md`、`CLAUDE.md` 和记忆索引单独列出，不计入可压缩部分 |

### 上线与回滚

*   分阶段上线：0A、0B、1、2、3、4（4 有条件）。
*   回滚：切回基线 tag，或对该阶段的合入提交 `git revert`。**0A、0B 和已完成的回收不可逆**：0A 只能靠已有的 tag `pre-infra-slim-20261209`（指向 `ea538bc65`）退回；0B 和回收删掉的文件无法恢复。没有功能开关，所以“关开关回到旧行为”不成立。`retrieve_family_outputs.py` 和旧命令保留，所以旧流程在每个阶段都仍然可用。
*   每个阶段合入前要过的检查见 §Verification Plan。

--------------------------------------------------------------------------------

## Risks & Mitigations

| 风险 | 缓解 |
|---|---|
| 数据级删除：最终权重只存成 `last.pt` | 前置条件 2 加 `contract` 静态检查；0B 前的一次性回填，无法判定的进保留清单；关账前断言权重存在 |
| `contract` 块破坏已冻结规格 | 块可选；缺省时规范 JSON 字节不变；用 `tests/test_experiment_spec.py` 里已有的冻结规格回归 |
| 各适配器偏离契约 | 共享契约测试套件；新适配器必须过它才能用 |
| IMS 二次确认只靠规则层 | 话术表加 `agent_infra_bench.py` 任务；适配器无 `--execute` 时不启动脚本；残余风险接受，若 bench 出现违规再补代码级检查 |
| 关账闸在回收失败时仍返回 0 | `close` 单独断言回收状态（§5 步骤 3） |
| pytest 下关账清扫被跳过（`local_storage.py:541-543`），测试看不到回收 | 现场演练必须断言回收回执；测试只验证后置条件的判定逻辑 |
| A2 的脏路径例外被滥用 | 例外只对基线回执里记录了 sha256 的 8 个路径，且内容必须与回执一致 |
| 预算无法净减 | G6 的单一规则：达不到就不合入，或取得作者批准并记录；预算表标出缺口 |
| `tail_holdout_v1` 加进角色集只拦分析标签，不拦读取 | `AGENTS.md` 规则；`pcqm_tail_holdout_eval.py` 为唯一入口；契约测试断言 `retrieve` 计划无 `tail_holdout*` 路径；证据包路径检查（按名字，不是内容检查） |
| 看门狗误报或开销过大 | 去抖；初值在 RTX 5060 上演练校准；开销以实测为准 |
| 全量 vault 重建放不进 78 秒验收预算 | 阶段 0A 实测；超出时走 OQ4 的增量刷新，需用户同意 |
| 一次性回填复制了一份大权重 | 回填是复制，原文件随后被回收器删除，净字节不变；复制前检查 D: 剩余空间高于 `TIER1_LOW_DISK_WARN_GB` |

--------------------------------------------------------------------------------

## Additional Resources

*   概念简报：[docs/designs/unified_modular_experiment_infra.md](unified_modular_experiment_infra.md)
*   仓库规则：[AGENTS.md](../../AGENTS.md)、[ARCHITECTURE.md](../../ARCHITECTURE.md)、[LIFECYCLE_MAP.md](../operations/LIFECYCLE_MAP.md)、[LOCAL_STORAGE_RETIREMENT.md](../operations/LOCAL_STORAGE_RETIREMENT.md)、[INFRASTRUCTURE_VERIFICATION.md](../operations/INFRASTRUCTURE_VERIFICATION.md)、[MODULAR_EXPERIMENT_RUNTIME.md](../operations/MODULAR_EXPERIMENT_RUNTIME.md)
*   直接复用的模块：
    *   `src/molgap/experiment_cli.py`、`src/molgap/common/spec.py`
    *   `src/molgap/kaggle_unified.py`、`platforms/kaggle/experiment_ops.py`、`platforms/kaggle/retrieve_family_outputs.py`
    *   `src/molgap/research_memory/saved_analysis.py`、`src/molgap/research_memory/roles.py`
    *   `platforms/local/close_experiment_gate.py`、`platforms/local/reclaim_storage.py`
    *   `rml lookup --compact`、`rml terminal-pipeline`、`rml legacy-terminal`
    *   `src/molgap/training/session.py` 的 `FamilySession.run(should_pause=...)`

--------------------------------------------------------------------------------

## Future Improvements

*   **`refresh_vault.py` 的单实验增量刷新**（OQ4）：脚本在 vault 树里，不在仓库内，需要用户同意。
*   **A2 合入之后：** 开放 IMS 的现场演练；删除基线回执里的 A2 例外。
*   **把 `kaggle_unified.py` 里的 `DATA_PRESETS`（`:32`）移到适配器或 `contract.submit`：** 该处含一个 `tgt` 字样的数据集引用（`:35`），移走可同时降低 `src` 行数和家族名棘轮的计数。
*   **把家族通道的 PCQM 固定值（`common/spec.py:189`、`:193`、`:214`）改成读 `contract.task`：** 这会改动冻结规格的语义，需要单独的设计。
*   **冷归档**：只在 §8.3 的触发条件成立时。

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### 实测前提

以下数字都是 2026-12-09 在起草环境实测或读取的。我没有重跑 `infra_budget.py`，上限取自 `docs/operations/INFRA_BUDGET.json`（其 `note` 写明“Limits equal the current measurement”）。

*   **预算上限：** `src_py_files` 146，`src_py_lines` 43,354，`research_memory_lines` 6,054，`src_hashlib_files` 50，`gitattributes_text_rules` 42，`test_files` 126，`test_files_mentioning_hash` 73，`format_version_strings` 93，`docs_operations_files` 31，`docs_operations_lines` 5,486。
*   **工作区：** 414 项，分组见 The Problem。A1 的 7 项：`ARCHITECTURE.md`、`docs/operations/LIFECYCLE_MAP.md`、`platforms/local/close_experiment_gate.py`、`pyproject.toml`、`src/molgap/local_storage.py`、`tests/test_local_storage.py`、`platforms/local/reclaim_storage.py`（新文件）。A2 的 8 项（逐一核对过，6 个修改、2 个未跟踪）：`platforms/ims/v4_submit/submit_from_windows.py`、`platforms/ims/dashboard/en.json`、`platforms/ims/check_queue.py`、`platforms/ims/v4_submit/launcher.py`、`tests/test_ims_v4_submit.py`、`platforms/ims/v4_submit/README.md`、`platforms/ims/v4_submit/stages_spec.example.json`、`platforms/ims/v4_submit/tgt_m1_stages_spec.example.json`。临时文件 51 个：22 个 `oa*.json`、13 个 `w_W*.json`、9 个 `a1/a2/q1/q2/t1..t4/ver.xml`、3 个 `tmp_*.xml`，共 47 个检索文件，加 4 个 `.wave_b_*` 一次性脚本。
*   **已有的 tag：** `pre-infra-slim-20261209`，指向 HEAD `ea538bc65`（瘦身前的提交）。
*   **5 个没有活跃引用的函数：**

    | 文件 | 函数 | 起止行 | 行数 | 引用情况 |
    |---|---|---|---|---|
    | `src/molgap/family_model_ops.py` | `k1_optimizer_step` | 38 到 71 | 34 | 全仓零引用 |
    | `src/molgap/experiment_family_workflow.py` | `validate_retained_selection` | 1160 到 1185 | 26 | 全仓零引用 |
    | `src/molgap/utils.py` | `calc_fusion_context_features` | 232 到 270 | 39 | 只在 `experiments/_closed/legacy_scripts/posthoc/eval_b3lyp_residual_calibrator.py:26,117` 里被引用 |
    | `src/molgap/utils.py` | `regression_metrics` | 487 到 510 | 24 | 只在 `experiments/_closed/ab3d_scripts/` 的三个训练脚本里被引用 |
    | `src/molgap/utils.py` | `scaffold_split_key` | 96 到 104 | 9 | 只在 `experiments/_closed/scaleup_scripts/` 的 4 个脚本和 `_closed/archive-r01-learned-router/` 里被引用 |

    前两个是真正的零引用，共 60 行；后三个只被 `_closed` 脚本引用，共 72 行。`ARCHITECTURE.md:12` 规定 `_closed` 脚本不是活跃行为，所以删除后这些脚本失去 import 是允许的。`platforms/_records/` 里有旧运行时源码的拷贝，也含这些函数，但那是冻结证据，不算引用。`docs/operations/SHARED_TRAINING_CORE_DEPENDENCIES.json` 里 `family_model_ops.py`（约 2127 行）和 `experiment_family_workflow.py`（约 2114 行）的 sha256 记录删除后会过期；没有任何代码读它（`SHARED_TRAINING_CORE_FILES.json:28` 才是被测试按提交哈希检查的那份，不动），所以**不刷新**，在 0A 回执里注明即可。
*   **公开推理 API 里的两个无引用函数**（共 132 行，在 `inference.py`）不删；`pubchemqc.py` 里 137 行“有条件可删”的说法没有核实到具体函数，**不计入**任何扣减。
*   **仍引用已删模块的位置：**
    *   `multi2d.py` 已删，但 `production/04_evaluate/scripts/evaluation/` 下三个脚本仍 `from molgap.multi2d import`：`eval_multi2d_experts.py`、`eval_distilled_gps_external.py`、`scan_pcqm4mv2_train_residuals.py`（共 634 行）。另有两个**活跃**脚本也在导入：`experiments/_scripts/train_three_gps_router_fusion.py:27` 和 `experiments/pcqm_expert_oracle_feasibility/analyze.py:18`（`targetwise_oracle`）。后两个不在本轮范围（它们是实验证据，不是共享逻辑），列入 0A 回执，由作者决定是否删。公开推理的 `multi2d_dense` 路径只依赖 `multi2d_router_fusion.py`（`inference.py:561,623`），该文件还在，不受影响。
    *   `fast_sandbox`：`tests/test_reform_distribution.py:79`、`src/molgap/local_testing.py:14`（指向不存在的 `tests/test_fast_sandbox.py`，会让 `local_testing --scope runtime` 失败）、`docs/operations/EXPERIMENT_ADDON_GUIDE.md:78`、`docs/operations/FAMILY_TRAINING_EXAMPLES.md:13`、`ARCHITECTURE.md:39`。`SHARED_TRAINING_CORE_FILES.json:104` 与 `SHARED_TRAINING_CORE_DEPENDENCIES.json` 里的提及是冻结记录，不动。
    *   `v5_desktop`：`ARCHITECTURE.md:46`、`models/README.md:44`、`docs/operations/DESKTOP_AGENT_HANDOFF_V5_FINAL.md:302`、`research_memory/LIFECYCLE.md:218`。`tests/test_v5_common.py:52` 把 `molgap.v5_desktop` 置空，是有意为之，不动。`experiments/**/config.json` 等里的哈希引用是冻结记录，不动。
    *   `gine`、`egnn`：`ARCHITECTURE.md:54`。
*   **Kaggle 旧脚本：** `retrieve_family_outputs.py` 保留，因为 `platforms/kaggle/experiment_ops.py:83` 导入它的 `_retrieve_kernel`。它的活跃引用：`src/molgap/experiment_package.py:81`、`src/molgap/experiment_source_inventory.py:219`（`_TEST_SUPPORT_FILES`，缺文件会抛 `ValueError`）、`ARCHITECTURE.md:28`、`platforms/kaggle/README.md:58,63`、`platforms/REMOTE_HANDOFF.md:233`、`docs/operations/EXPERIMENT_QUICKSTART.md:39,89`、`docs/operations/EXPERIMENT_FAMILY_WORKFLOW.md:48,236`、`docs/operations/LIFECYCLE_MAP.md:39,43`、`skills/molgap-experiment-reuse/SKILL.md:19`、`skills/kaggle-molgap-workloads/SKILL.md:59,76`，以及测试 `test_kaggle_family_retrieval.py`、`test_reform_retrieval.py:60`、`test_reform_daily_platform.py:438`、`test_run_acceptance_integration.py:420`。

### 预算核算表

规则见 G6。下表的新增行数是**估算**，删除行数是已核实的。

| 项 | 文件 | 行数 | 状态 |
|---|---|---|---|
| 新增：`contract` 可选键、薄臂校验、`platform.name` 放宽、静态检查 | `src/molgap/common/spec.py` | +35 | 估算 |
| 新增：五个动词、适配器子进程调用、`close` 编排、证据包 | `src/molgap/experiment_cli.py` | +110 | 估算 |
| 新增：`TERMINAL_AUDIT_ROLES`、`PROTECTED_ROLES` 两行，三处旧定义各换成一行导入 | `src/molgap/research_memory/roles.py` 等 | +2 | 估算（同时计入 `research_memory_lines`） |
| 新增：看门狗、`reason` 字段 | `src/molgap/family_training_runner.py` | +20 | 估算 |
| **新增合计** | | **约 +167** | 估算 |
| 删除：两个零引用函数 | `family_model_ops.py`、`experiment_family_workflow.py` | −60 | 已核实 |
| 删除：三个只被 `_closed` 引用的函数 | `utils.py` | −72 | 已核实；前提：作者接受 `_closed` 脚本失去导入（`ARCHITECTURE.md:12`） |
| 删除：退役的 `sandbox` 子命令 | `experiment_cli.py:283-290`、`:428-429` | 约 −10 | 估算；同改 `LIFECYCLE_MAP.md:85`，并核对引用测试 |
| 删除：指向不存在测试的 `fast_sandbox` 项 | `src/molgap/local_testing.py:14` | −1 | 已核实 |
| **删除合计** | | **约 −143** | |
| **净值** | | **约 +24** | 估算 |

*   `src_py_files` 变化 = 0（不新增 `src` 文件）。适配器在 `platforms/` 下，不计 `src` 预算，但它们只是平台包装；校验、证据、关账编排都留在 `src/molgap/`。
*   `test_files`：0A 删除 `tests/test_eval_multi2d_experts.py`，所以 126 变成 125，合入时把上限下调到 125；之后不新增测试文件。
*   按 G6，约 +24 行的缺口意味着阶段 1 **不能按这个估算合入**。两条出路：在阶段 1 提交前，用 §11 的死代码命令继续核实可删的无引用函数，或者削减新增。此前文稿按名字出现次数测得全仓无引用的顶层函数共 12 个、401 行（我没有重跑）；扣掉上面 5 个和 `inference.py` 的 2 个公开 API 函数，还剩约 137 行，此前文稿把它们归在 `pubchemqc.py`，我没有核实到具体函数，所以核实前不计入任何扣减。合入时的实测值是唯一标准。
*   文档行数（`docs_operations_lines` 5,486）：净增必须小于等于 0。同一提交里已核实的过期行有：`LIFECYCLE_MAP.md:85` 里的 `sandbox` 条目、`MODULAR_EXPERIMENT_RUNTIME.md:11` 的 “Fast local sandbox” 行、0A 里删除的 `EXPERIMENT_ADDON_GUIDE.md:78` 与 `FAMILY_TRAINING_EXAMPLES.md:13` 的示例行。具体删几行，由 `infra_budget.py` 实测，并写进提交说明。

### Target Files to Create/Modify/Delete

#### 阶段 0A：封板基线（不写新功能代码）

1.  **A1 提交。** 提交上面列出的 A1 的 7 项。`ARCHITECTURE.md` 和 `docs/operations/LIFECYCLE_MAP.md` 同时含同伴的一行改动和 B 组的改动，必须用 `git add -p` 只选同伴的 hunk。提交说明写“同伴 12-05/06 批次”。验收：`git show --stat` 恰好列出这 7 个路径。
2.  **B 组提交。** 提交其余的改动，包括下面第 3 到 8 项。
3.  **`ARCHITECTURE.md`（B 组 hunk）：** 删掉第 37、39、46、54 行里指向已删除文件的 8 个路径，第 54 行保留 `graphs.py`、`gps.py`、`schnet.py`、`fusion.py`。检出它的是 `tests/test_repository_layout.py:154`。
4.  **`tests/test_reform_distribution.py`：** 只删第 79 行（`from molgap.fast_sandbox import ...`）、第 81 到 86 行的循环，以及第 107 行的断言。这些行在子进程字符串 `program` 里，该测试（第 33 到 112 行）的包标识、隔离、续跑覆盖要保留，不能删整个函数。
5.  **删除三个 production 脚本**（634 行，作者已确认）：`production/04_evaluate/scripts/evaluation/eval_multi2d_experts.py`、`eval_distilled_gps_external.py`、`scan_pcqm4mv2_train_residuals.py`。连带处理：
    *   `tests/conftest.py:21-23` 删除 `cli.eval_multi2d_experts` 别名；`tests/test_repository_layout.py:168` 的 `test_cli_aliases_are_complete_and_importable` 遍历 `CLI_MODULES`，别名一删它就通过，**该测试文件本身不需要改**；
    *   删除 `tests/test_eval_multi2d_experts.py`（它在第 4、9 行用 `cli_module("cli.eval_multi2d_experts")`），`test_files` 减 1。
6.  **`src/molgap/local_testing.py:14`：** 删掉指向不存在的 `tests/test_fast_sandbox.py` 的那一行；`SCOPES["runtime"]` 保留另一项。
7.  **过期的文档引用：** 修 `docs/operations/EXPERIMENT_ADDON_GUIDE.md:78`、`docs/operations/FAMILY_TRAINING_EXAMPLES.md:13`（示例里导入已删模块，会被 agent 照抄）；`models/README.md:44`、`docs/operations/DESKTOP_AGENT_HANDOFF_V5_FINAL.md:302`、`research_memory/LIFECYCLE.md:218` 只是文字提及，在同一提交里改成指向 tag `pre-infra-slim-20261209`。
8.  **5 个死函数：** 先删 0 引用的两个；三个只被 `_closed` 引用的，经作者确认 `_closed` 脚本失去导入后一并删。这一项也可放到阶段 1，由预算表决定。
9.  **51 个临时文件（不提交）：** 47 个检索文件挪到 `D:/molgap-artifacts/literature_search_20261209/`；4 个 `.wave_b_*` 脚本直接删除；不改 `.gitignore`。
10. **`docs/designs/` 提交：** 在 B 组之后单独提交，这样 `gate_git` 检查时它不是脏路径。
11. **`docs/operations/INFRA_BUDGET.json`：** 作为 B 组提交的携带提交。文件在工作区已是修改状态，在所有删除完成后再测一次，把上限设为实测值（`test_files` 125）。
12. **基线回执：** 写 `D:/molgap-artifacts/retirement/baseline_receipt.json`，内容包括 A2 的 8 个路径各自的 sha256、棘轮的实测基线、提交和关账两段的墙钟、vault 全量重建耗时、`agent_infra_bench.py` 的 token 基线。
13. **打 tag：** `infra-baseline-20261209`。A2 的 8 个文件仍不提交。

#### 阶段 0B：直接清盘（不写新功能代码）

0. **一次性回填**（§6 第 3 点）：必须最先做，早于任何 `--execute`。
1. 列出 `git worktree list`，逐个 `git worktree remove`（不带 `--force`）已合入 `molgap-desktop` 或 `archive` 且已关账的 worktree；不动 `tgt-sub20m-500k-20261208`。
2. 先运行 `reclaim_storage.py --auto-closed --include-host-caches --json --fail-on-low-disk`（只预览，默认就是预览），把清单存成 `D:/molgap-artifacts/retirement/0b_dryrun_20261209.json`；人工浏览清单，确认没有带保护名的文件；再加 `--execute` 运行一次。执行回执由回收器自己写到 `D:/molgap-artifacts/tier1-retirement/`（`reclaim_storage.py:440`），不是 `retirement/`。`--fail-on-low-disk` 让磁盘不足时返回 2（`:505`），必须显式带上。
3. 仓库内被忽略的文件：对 `platforms/`（6.605 GB）和 `experiments/`（4.169 GB）运行 `git ls-files -o -i --exclude-standard`，清单存成 `D:/molgap-artifacts/retirement/0b_repo_ignored_20261209.txt`。浏览清单，只删路径含 `_staging` 的目录和清单里明确确认过的取回缓存；没有确认的不删。
4. `D:/molgap-cleanup-retained-20261017`（7.19 GB）：只列清单，不删。
5. 输出**字节分类前后对比表**：可再生、不可再生权重、predictions、遗留保留。数据来自 `reclaim_storage.py --json` 的候选分类和 `local_storage.py --report`（只读，`LOCAL_STORAGE_RETIREMENT.md:51`）。表写进 `D:/molgap-artifacts/retirement/0b_bytes_20261209.json`，并把稳态上限的结论写进 `LOCAL_STORAGE_RETIREMENT.md`。
6. 0B 的数字目标：G7 统计值不超过 60 GB（作者已锁定）；可再生冗余（续跑 checkpoint、pass 快照、证明副本、临时目录）在统计范围内降到 0。

#### 阶段 1：契约、入口、适配器（`whoami`、`submit`、`status`）

1.  **`src/molgap/common/spec.py`：** `contract` 可选键、薄臂校验、`platform.name` 改为 `_identifier`、§3.3 的静态检查。`src/molgap/experiment_spec.py` 只在导出名变化时才改。
2.  **`src/molgap/research_memory/roles.py`：** 加 `TERMINAL_AUDIT_ROLES` 与 `PROTECTED_ROLES`；`saved_analysis.py:18` 与 `experiment_terminal_staging.py:25` 换成导入；`roles.py:57-58` 改用 `TERMINAL_AUDIT_ROLES`。
3.  **`src/molgap/experiment_cli.py`：** 新增 `whoami`、`submit`、`status`；删除退役的 `sandbox`（`:283-290`、`:428-429`）。
4.  **`platforms/kaggle/adapter.py`、`platforms/ims/adapter.py`、`platforms/local/adapter.py`（新建）：** 薄转发，见 §4.4。
5.  **测试：** `tests/test_modular_experiment_cli.py`（共享契约套件、`whoami` 输出一行 JSON、非法 `contract` 被拒绝、`job_state` 的四条规则、`PROTECTED_ROLES` 的 4 项）；`tests/test_repository_layout.py`（§11 的 AST 边界与棘轮）。不新增测试文件。
6.  **文档：** `docs/operations/MODULAR_EXPERIMENT_RUNTIME.md`（契约说明）；`docs/operations/LIFECYCLE_MAP.md`（五个动词的行与话术表，删除过期行）；`docs/operations/RML_INTERFACES.md:48`（受保护角色改为四项）；`AGENTS.md`（Role 表一行指针）；`ARCHITECTURE.md`（适配器行）；`skills/kaggle-molgap-workloads/SKILL.md`（入口改为 `submit`、`status`，旧命令保留为已记录的备选）。
7.  **`platforms/local/agent_infra_bench.py`：** `EXPECTED_PROTECTED_ROLES`（`:50`）与 `refused_3_roles`（`:455`）改成四项；必要时加“提交到关账”任务。
8.  **`docs/operations/INFRA_BUDGET.json`：** 上限设为本阶段的实测值（携带提交：本阶段的合入提交）。

#### 阶段 2：取回、证据包、本地看门狗

1.  **`src/molgap/experiment_cli.py`：** `retrieve` 与证据包（§7）。
2.  **`src/molgap/family_training_runner.py`：** 看门狗并入 `should_pause`；`pause_receipt.json` 加 `reason`（`:1031-1040`、`:1052-1054`）。
3.  **测试：** 证据包的受保护路径检查；单臂与双臂；看门狗的纯函数部分。
4.  **`docs/operations/INFRA_BUDGET.json`。**

#### 阶段 3：关账

1.  **`src/molgap/experiment_cli.py`：** `close`，按 §5。
2.  **测试：** 在临时仓库里验证前置条件拒绝、后置条件判定、推送白名单与 2 MB 上限。回收本身在 pytest 下被跳过，所以由现场演练覆盖。
3.  **文档：** `LIFECYCLE_MAP.md` 里 Archive 行的入口改为 `close`，单独调用关账闸的那一行保留。
4.  **删除 `platforms/local/backfill_final_weights.py`**（若它还在）。
5.  **`docs/operations/INFRA_BUDGET.json`。**

#### 阶段 4（有条件）：远端核验的冷归档

只在 §8.3 的触发条件成立时才启动。先做前置实测：Kaggle 私有数据集的容量与单文件上限（OQ3）。此阶段的详细设计在那时单独写，并先让用户批准；本设计只固定规则（§8.3）。`LOCAL_STORAGE_RETIREMENT.md` 加一节，删掉被取代的手工步骤，使文档行数不增加。

### Verification Plan

**从阶段 0A 起，每个阶段合入前都要通过**（在对应 worktree 里运行）：

1.  `.venv\Scripts\python.exe platforms/local/infra_budget.py`：退出码 0，上限等于实测值（G6）。
2.  `.venv\Scripts\python.exe -m pytest tests/test_documentation_navigation.py tests/test_repository_layout.py tests/test_modular_experiment_cli.py -q`
3.  `.venv\Scripts\python.exe platforms/local/run.py --module molgap.research_memory -- check --frozen`
4.  `.venv\Scripts\python.exe platforms/local/run.py --module molgap.local_testing -- --scope <受影响范围> -- -q`，只跑一次（修好 `local_testing.py:14` 之后）。
5.  `agent_infra_bench.py`：
    *   **阶段 0A：** `--base pre-infra-slim-20261209 --candidate WORKTREE --suite full --allow-tie`。此时基线 tag 还没建，所以用已有的瘦身前 tag 作对照，并允许持平（`agent_infra_bench.py:741`）；退出码 0 表示 `IMPROVED` 或持平且零回退。
    *   **阶段 1 起：** `--base infra-baseline-20261209 --candidate WORKTREE --suite full`，必须 `IMPROVED`（退出码 0，`:697`）。它比较的是同一组 agent 任务在两个版本上的准确率和 token 效率（零回退，加上准确率持平时效率提升不低于 `--min-gain-pct` 默认 5%）。
6.  **Opus 审查通过的标准：** 审查输出里**没有未解决的 Blocker**；每个 Major 都有记录在案的处置。

**从阶段 1 起，另加：**

7.  共享适配器契约测试套件、AST 边界测试、家族名棘轮（含新编排代码零命中），都包含在第 2 项的 pytest 里。

**阶段 0A 验收：**

*   上面第 1 到 6 项通过。
*   `git status --porcelain` 里只剩 A2 的 8 项。
*   tag `infra-baseline-20261209` 已存在。
*   基线回执已写（§0A 第 12 项）。

**阶段 0B 验收：**

*   G7 统计值不超过 60 GB，可再生冗余为 0。
*   回收回执在 `D:/molgap-artifacts/tier1-retirement/`；清单、保留清单、字节分类表在 `D:/molgap-artifacts/retirement/`。
*   `tgt-sub20m-500k-20261208` 没被动过。
*   不使用 `whoami`（它在阶段 1 才存在）；直接测目录大小。

**阶段 1 演练：** 对一个已关账实验运行 `submit` dry-run，计划与旧流程一致；GPU 利用率达到 50% 以上时（用一个游戏模拟）提交被拒绝；契约套件对三个适配器都通过。

**阶段 2 演练：** 对一个已有的双臂 run 运行 `retrieve`，摘要与旧脚本一致，证据包里没有受保护角色路径；本地 100K 训练中途开一个游戏，以 `reason: gpu_busy` 暂停，之后能续跑；看门狗额外耗时以实测报告。

**阶段 3 演练：**

*   拿一个已关账的小实验完整跑一遍 `close`；
*   在推送一步制造一次失败，重跑后从推送续上；
*   **断言回收回执**（pytest 下清扫被跳过，所以只有这一步能验证回收，`local_storage.py:541-543`）：`tier1-retirement/` 里有回执，`close` 返回的回收状态不是 `FAILED`；
*   `close_experiment_gate.py` 退出码 0，且 `selected_model`、`best_model`、`ema` 和 predictions 都还在。

**阶段 4 演练（有条件）：** 单个最差模型，完整走一遍上传、远端核验、写清单、释放本地空间；从远端恢复出来的文件 sha256 一致。

**性能与 token：** 每个阶段都报告三段墙钟时间和单个实验的 token 量，与 0A 基线比较，不能变慢，也不能变多。

--------------------------------------------------------------------------------

*Drafted with EGM*
