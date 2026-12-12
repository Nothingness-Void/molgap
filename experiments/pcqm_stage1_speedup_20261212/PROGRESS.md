# 训练提速（RTX 5060 8GB）：进展

分支 `codex/exp/pcqm-ceiling-speedup-20261212`（从 `codex/exp/pcqm-stage1-ceiling-push-20261211` 的 6fb85a469 分出），
工作树 `D:/molgap-worktrees/speedup-20261212`。只提交，不推送。不改别的会话的分支、文件、链路。
显卡规则：`D:/molgap-artifacts/gpu_queue/control_done.flag` 出现且显卡空闲后才上 GPU；做完写 `speed_done.flag`。

## 开工记录（2026-12-12 16:20 JST）

- 交接笔记 `speed_handoff_notes.md` 不存在，自己重做。
- 显卡当前被别的会话的 `c1_control`（15:31 启动，pass 22/40，每遍约 134 s，预计约 17:05 结束）占用。我现在只做 CPU 侧工作。
- 工作树里已有两份别人预先放好的草稿：`fast_c1.py`（C1 每 N 遍评估一次，最后一遍必评）和 `speed_bench.py`
  （等标志后跑小规模 C1 对比，**无论结果如何都写 speed_done.flag**）。`fast_c1.py` 保留使用；
  `speed_bench.py` 不直接跑，因为它会在只测完评估间隔后就把显卡交出去，而我还要测更多项。
- 没有等待进程在跑（已查进程表）。

## 现状数字（来自 c1_control.log）

- C1：train 约 120 s/遍（250K 行，977 步，约 123 ms/步），评估 13.5 s/遍，每遍 134 s；VRAM 峰值 2.24 GB。
- 前半段：约 83 ms/步（B=256，沿用交接说法，待实测）。

## 代码结构要点（读代码得出，未实测）

- 批已按大小排序且固定（`Cohort.batches` / `Batches`），形状（B, L）每批只有少数几种；L 取决于该批最大分子。
- 每步重复算的静态量：`prepared_shortest_path` 循环最多 20 步（每步约 5 个小内核，结果只依赖拓扑）、
  邻接/度、`pair_index`（`nonzero`，**会让 CPU 等 GPU 同步**）、`true_bins`、`dense_positions`。
- C1 每步 = 冻结 M1 前向（Dropout 开着，不能缓存结果）+ M3 前向反向 + 两次 `pair_index`。
- 引擎已经用了 fused AdamW 和 foreach EMA，这两项不是瓶颈。
- 无 triton（Windows），`torch.compile` 的 inductor 路线不可用；CUDA 图不依赖 triton。
- CUDA 图的难点：每批的 N（原子数）、E（键数）、P（原子对数）都不一样，捕获需要补成静态形状。

## 计划（按"改变结果的程度"从低到高）

1. 不改结果：C1 每 5 遍评估（`fast_c1.py`）；静态输入缓存（最短路、度、pair_index、bins，首遍算完存 GPU）；
   去掉每步的同步点。
2. 先实测再决定：CPU 入队时间 vs GPU 完成时间，判断是启动受限还是显存带宽/算力受限。
3. 若启动受限：按 (B, L) 分桶 + 补齐静态形状的整步 CUDA 图。
4. 只测速度、标明会改结果：TF32、bf16。
