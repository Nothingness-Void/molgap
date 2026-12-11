# 前半（2D 图 → 重原子对距离分布）冲天花板：进展

分支 `codex/exp/pcqm-stage1-ceiling-push-20261211`，工作树 `D:/molgap-worktrees/ceiling-push-20261211`。
开跑前的门槛在 `protocol.md` 和 `protocol_addendum_1.md`。

## 开工记录（2026-12-11 约 20:30 JST）

- Kaggle 剩余 GPU：kaggle1 13.81 h，kaggle2 11.28 h，kaggle3 10.09 h，12-12 09:00 重置。
- 磁盘：D 盘余 139 GB，C 盘余 66 GB，`D:/molgap-artifacts` 54 GB。
- 背景核实：M1/全量 M1 的众数读数数字与任务描述一致。T10/T12（xtb）此前已跑完
  （299 个分子；|Δgap| 中位 86 meV，粗随机下限 30 meV，见 rotdiag 目录），没有重跑。

## 阶段 0：同口径基线（零训练，完成）

dev [500000,550000)，DFT 有效分子，按原子对合并。`lt8` = 真值 < 8 Å。

| 模型 | 读数 | MAE | RMSE | ≤0.2 | ≤0.1 | ≤0.05 | 选谷错误 |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 500K | 众数（原口径） | 0.2136 | 0.456 | 77.4% | 71.8% | 49.0% | 32.4% |
| M1 500K | **中位数** | **0.1850** | 0.382 | 77.5% | 70.6% | 53.0% | **29.8%** |
| M1 500K | 最大质量 ±0.1 窗口 | 0.1966 | 0.434 | 78.2% | **72.9%** | 62.0% | 30.9% |
| 全量 M1（样本内） | 众数 | 0.1918 | 0.429 | 80.3% | 75.2% | 52.0% | 28.4% |
| 全量 M1（样本内） | **中位数** | **0.1620** | 0.345 | 80.3% | 73.6% | 55.6% | **26.3%** |
| 全量 M1（样本内） | 窗口 | 0.1731 | 0.404 | 81.2% | **76.4%** | 65.7% | 26.8% |
| TGT（论文，纯 2D + refiner，他们的样本外） | — | 0.152 | 0.378 | 80.1% | 75.19%（任务给定） | — | — |

- 只换读数：MAE 降 13–16%，不用任何训练。MAE 看中位数，≤0.1 看窗口读数。
- 8 次 dropout 采样平均几乎没有增益（全量中位数 0.1625 对 0.1620）。
- 口径校准：同样的算法下 RDKit 基线 MAE 0.275 / RMSE 0.549，TGT 报 0.248 / 0.541。大体一致，
  但不是逐位同一口径。
- **全量 M1 的所有数字都是样本内**（它训练过 dev 行），不能拿来和 TGT 比高低。
  样本外的全量数字需要一次排除 dev 的全量训练（阶段 3）。

## 阶段 2：500K 筛选 wave 1（Kaggle，运行中）

21:15 JST 提交（v2；v1 因启动器环境变量冲突两分钟内报错，未训练）。每账号一个双 T4 kernel：

| kernel | 两个臂 |
|---|---|
| nothingnessvoid/molgap-s1-ceiling-w1-kaggle1 | tri_recycle、tri |
| kaseichou/molgap-s1-ceiling-w1-kaggle2 | recycle、base（同代码新对照） |
| nvoid912/molgap-s1-ceiling-w1-kaggle3 | l1head、reg |

取回后：`score.py run --name <臂> --arch <臂> --ckpt <final_ema.pt>`，再
`score.py diff --base m1_500k --cand <臂>`（`--base base` 同样要过）。

附带：private 数据集 `kaseichou/molgap-m1-full-teacher-v1` 已上传但未使用（distill 臂在提交前撤掉，
因为老师见过 dev 行）。

## 阶段 1：复现 PubChemQC 的初始结构（本地，进行中）

原流程（Nakata, arXiv 1512.08572）：**InChI** → Open Babel `--gen3d -addH` → PM3 → HF/STO-6G →
B3LYP/6-31G*。结果见下一次更新；`obabel_repro.py`、`summarize_ob.py`。
