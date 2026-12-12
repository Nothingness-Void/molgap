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

## 16:45 更新：CPU 侧已做完、已提交（d97e37ba1, e5987e0ee），GPU 上从未跑过

交接笔记 `speed_handoff_notes.md` 在 16:27 出现，已读。它说 pair_index 缓存"收益约 0"、CUDA 图"需要先探测"，这两条都是推断，我用测量来判。

已做、已在 CPU 上验证：

| 文件 | 内容 | 验证 |
|---|---|---|
| `fast_cache.py` | 批常驻显存；最短路/邻接/度/填充掩码每批只算一次；`pair_index`（含 `nonzero` 同步）和 `true_bins` 每批只算一次；C1 训练批只拼一次 | `test_cache_cpu.py`：损失和全部梯度**逐位相同**（含第二次命中缓存） |
| `fast_c1.py` | `--eval-every N`（最后一遍必评）、`--static-cache`、`--light`、`--no-finalize`；每步 CPU 入队 vs 同步实测（判断是否启动受限） | 导入链在 CPU 上走通，补丁生效 |
| `padded.py` | 只把边表 E 和原子对表 P 补成静态长度（dense (B,L) 保持精确），整步（前向+反向+裁剪+fused AdamW）按精确 (B,L) 一张 CUDA 图；EMA 留在图外 | `test_padded_cpu.py`：损失逐位相同，325 个梯度里 2 个差相对 1e-7（补齐行数改了求和顺序）。**所以补齐路径只能报"噪声内"，不报"逐位"** |
| `probe_front.py` / `window.py` / `compare.py` | 前半段步时探针；一个有时限的 GPU 窗口队列（等标志+空闲）；权重比较 | 语法与导入检查；GPU 上未跑 |
| `graph_rng_test.py` | 10 秒：图内 Dropout 与 `manual_seed` 是否一致；图重放整步 vs 普通执行 | 未跑 |

关键设计决定：
- 生产链是**非确定性**的（`run_cf*.sh` 没传 `--deterministic`），所以速度以非确定性组为准；"位级一致"只能用确定性组证，且先要确认确定性原版重复两次是否逐位相同（`Fd_orig_1/2`、`Cd_orig/_2`），不相同则位级比较作废，只比噪声底。
- 噪声底：`F_orig`/`F_orig_2`、`C_orig`/`C_orig_2` 两次原版。
- `window.py` 队列跑完后 20 分钟内没人 `--release` 就自动写 `speed_done.flag`，保证镜像折不会被永远卡住。
- C1 的整步图**没做**：C1 要在一步里跑两个骨干（冻结 M1 带 Dropout + M3），还要补 `delta` 散射和 KL 项，先用窗口里的"CPU 入队 vs 同步"数字判断 C1 是否真受启动开销限制，再决定是否申请第二个窗口。
- 本机 `python3` 是空壳，`python3 - <<EOF` 的就地修改会静默失败（丢过一次编辑）。以后用 `.venv` 的 Python + `assert count == 1`。

## 17:00 审查（audit 子代理）处理

- 补齐路径在 GPU 上不会逐位一致（GEMM 行数变了，cuBLAS 可能换算法）：判读只看最大权重差与噪声底（`F_orig` vs `F_orig_2`），不看哈希。
- C1 的 `--deterministic` 在 exrbf_train 里是严格模式，会因 bincount/NLLLoss 报错：`fast_c1.py` 已改成 `warn_only`，与探针一致。
- 缓存预算只在首次搬运时估算（2.8 倍），之后建的最短路/对下标/打包数组没计入：窗口只有约 100 批，安全；**整条真实链路用 `--static-cache` 之前必须看窗口里的 `FASTCACHE` 行与 `vram_used_gb`**。C1 训练批 CPU 备忘不淘汰，整链路 RSS 要看。
- 已修：缓存只在 device=="cuda" 时命中；窗口等待时每 2 分钟打印显卡读数。
- **整步图路径（FrontGraphStep）没有任何 CPU 测试覆盖（捕获/预热还原/学习率同步/回退），只有 GPU 微测试 `graph_rng_test.py` 的玩具模型**——上 GPU 前一律视为未验证。C1 作业永远不走图。
- 空跑时有一次 `CUDA_VISIBLE_DEVICES=""` 没生效，模型被放上了显卡（约 47 MB，不到两秒，无计算），随即退出。之后改用 `os.environ` 设 -1 的空跑。
