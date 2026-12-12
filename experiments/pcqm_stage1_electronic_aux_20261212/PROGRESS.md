# 前半段多预测电子结构信息（xtb 辅助标签）：进展

分支 `codex/exp/pcqm-stage1-electronic-aux-20261212`，工作树 `D:/molgap-worktrees/electronic-aux-20261212`。
并行的另一路（天花板/交叉拟合，分支 `codex/exp/pcqm-stage1-ceiling-push-20261211`）：不碰它的分支、工作树、目录和 Kaggle 任务。

## 开工记录（2026-12-12 12:00 JST）

- 误开会话“前半段电子结构信息预测”已停；留下的只有本分支（与 molgap-desktop 同一提交）和工作树里一个读 SDF 的脚本 `sdf_head.py`，已接手使用，无冲突。
- 本地：RTX 5060 空闲（占用 1.4 GB），8 核 / 16 线程，空闲内存 13.7 GB。D 盘余 144 GB，C 盘余 66 GB。新增空间上限 50 GB。
- xtb 6.8.0（`D:/molgap-artifacts/xtb_env_rotdiag`，用户 12-11 批准）。官方训练集 DFT 构象来自 `D:/molgap-artifacts/dft_geometry_source_20261121/pcqm4m-v2-train.sdf.tar.gz`（官方来源，无新下载）。
- xtb 速度（GFN2，单点，含启动）：0.093 s/分子/进程，SCF 本身约 12 ms。500K 约 1.6 h（8 进程），全量 325 万约 10 h。`xtb` 的 “normal termination” 写在 stderr。
- 标签（`xtbfeat.py`）：每个重原子的部分电荷（含 H 并入的组电荷与单原子电荷）、HOMO/LUMO 原子权重（molden 系数平方，H 并入）、重原子键的 Wiberg 键级、
  分子级 HOMO-1/HOMO/LUMO/LUMO+1/gap/偶极矩/能量。molden 的 d 壳按 6 个笛卡尔函数存系数（5 个会错位）。
