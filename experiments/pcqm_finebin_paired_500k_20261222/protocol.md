# Protocol: 253-bin front against 64-bin front, same-seed pairs (500K)

Registered 2026-12-22, before any new run. The user approved this training ("可以，补配对训练"). Local RTX 5060 only.

## Conditions, verbatim (drafted by the user's other session, not the user's words)

> 范围：500K，只补 64 箱对照臂缺的种子，让已有的 4 个 253 箱后半段种子各有一个同种子对照。其他全部和 253 箱臂一致（同一个 M2、数据顺序、轮数、精度、读数），只有前半段不同。如果旧的 253 箱臂有哪项对不上，先写明，不要悄悄改配方。只用本地显卡，不提交 Kaggle/IMS/Colab，不推送，不碰尾部保留集和官方验证/测试集。不重开极性氢，不做全量，不加别的臂。
>
> 评分：开发集 [501000,550000)，K=1、最终 EMA，每个种子算 253 箱减 64 箱，配对块 bootstrap 取最宽 95% 区间。种子 42 已经看过，单独列出，判定以新补的种子为主。
> - 通过：新补种子的平均 ≤ −0.8 meV，全部为负，且至少三分之二的种子区间上界 < 0。
> - 放弃：平均 > −0.4 meV。
> - 其他为灰区。
>
> 同时把新点加进 Z3 的弹性拟合，标明它们共用一个前半段，不算独立的前半段。并写明这只说明后半段种子之间稳不稳，前半段本身的种子差异没有测到。

## What exists (found before registration)

Every 253-bin and 64-bin record below has the same trainer and data hashes, M2 (`460698c2`), 20 passes, batch 256, fp32,
learning rate, EMA and normalization. Only the front and, for new runs, the machine differ.

| Back seed | 253 bins (T4) | 64 bins | Status |
|---|---|---|---|
| 42 | 90.460 | 91.676 (T4; rerun 91.793) | seen; listed apart |
| 43 | 90.838 | 91.878 (T4, lane B of `pcqm_c1_passes40_500k_20261216`) | exists, not retrained; its mean was seen before registration |
| 44 | 90.423 | missing | **train here** |
| 45 | 90.639 | missing | **train here** |

(MAE in meV on all 50,000 dev rows, as stored by the trainer.)

Paired result of the two stored seeds, computed with the scorer before any new run: seed 42 -1.270 [-2.029, -0.489], seed 43
-1.092 [-1.982, -0.173] meV; no recipe field differs in either pair.

## Reading of the conditions, fixed now

- "New seeds" are 44 and 45. The verdict uses only them. With two seeds, two thirds means both intervals must end below 0.
- Seeds 42 and 43 are listed apart. The mean of 43-45 is reported and decides nothing.
- Seed 42 uses the original 64-bin run (91.676), as in earlier records; the rerun is reported.
- Score: `dev_predictions.npz`, `k1_single`; `molgap.router.block_bootstrap_widest`.
- No overlap with an older registered rule was found: the 2026-12-11 protocol compared each fine seed with the seed-42 control.

## Known mismatch

The 253-bin runs used a Tesla T4 with torch 2.11.0; the new controls use an RTX 5060 with torch 2.7.1. Other records of one
recipe (35-pass 64-bin front, seed 42) give 91.21 on the 5060 and 91.42 and 91.52 on T4. That is one local run: it
hints that a local control may score about 0.2-0.3 lower, which would shrink the measured gain. No correction is applied.

## Limits known in advance

- All 253-bin runs share one front, and all 64-bin runs share one front. This tests only whether the gain holds across back
  seeds. Front seed variation is not measured.
- The seed changes batch order and dropout. All backs start from the same M2.
- Dev rows were used many times. Only the final-pass EMA is scored.

## Runs and guards

`train_control.py --seed 44|45`, one at a time through `local_sched.py`; workers 0; a checkpoint every pass; the same command
resumes. It stops when free host RAM falls below 3 GB or the card passes 7.2 GB. A failed run resumes with the same recipe;
a recipe change stops the work. Estimate: `PROGRESS.md`.

## Addendum before the runs (pre-run review; no threshold changed)

- The 253-bin scores of seeds 44 and 45 (90.423, 90.639) were seen before registration. Their controls were not.
- The platform shift rests on one local run. If it is real, a PASS is safer. If the mean lands within about 0.3 meV above -0.4 or
  -0.8, the platform may have caused the ABANDON or GREY reading; the decision must say so, without correcting or re-judging.
