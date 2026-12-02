# Full-scale DeMol-CIN (BF16 + B512 VRAM-Resident) on IMS

Test whether replacing GPT-T seed 43 with a full-scale DeMol-CIN member improves the fixed two-member GPT-T ensemble (85.349 meV) on `tail_holdout_v1`.

## Supersedes 2026-11-29 slow FP32 B128 run

Job `2223862.ccpbs1` (FP32, batch 128, deterministic, CPU DataLoader) ran at 6,106 s/pass (~103 h total across 5 segments) at 29.25/30.59 GB host RAM and was stopped after pass 5/60 to save IMS points. Its 65 verified cell-cache shards (`source_idx` 0..3,249,999, 8.1 GB) are reused read-only and streamed into A100 VRAM (~4.27 GB).

BF16 job `2238273` was killed at the 15 GB cgroup limit. The r2 run added buffered shard reads and advisory cache eviction after I/O. The r3 run `pcqm-demol-full-bf16-b512-20261201-r3-s42` disables EMA autograd tracking, logs host RSS around checkpoint writes, and resumes passes 8–60 from job `2245781`'s pass-7 checkpoint. The run spec pins the read-only bootstrap by SHA-256. Subsequent segments resume from r3's own checkpoint.

## Training contract

- Model: standalone `DeMolCIN` (capped rings, `drop_path=0.10`), seed 42, FP32 master weights, optimizer, EMA, and loss; BF16 autocast forward/backward with TF32 enabled and non-deterministic GPU kernels.
- Data: rows `[0, 3,250,000)` only (`source_idx < 3,250,000` verified at load; `tail_holdout_v1` never touched); target mean `5.69484785548952` eV, std `1.1609073178422544` eV.
- Optimization: physical batch 512 (`drop_last`), 60 passes (`380,820` steps), fused AdamW `lr=0.002` (`sqrt(4)` scaling), weight decay `0.05`, clip `1.0`, 4-pass warmup + cosine to `1e-6`, primary EMA `0.996006` (`0.999^4`), auxiliary EMA `0.9996` (`0.9999^4`).
- Resources: IMS H queue, 1 A100, 8 CPU cores, 4 OpenMP threads, 15 GB cgroup memory, and 14 h single-segment walltime (atomic per-pass checkpoint and clean exit 2 for resume).
- Evaluation & fusion rule: select pass-60 primary EMA, score once offline on `tail_holdout_v1`, compare equal-weight `DeMol s42 + GPT-T s42` vs `GPT-T s42 + s43` (85.349 meV) with 2,000 paired row bootstraps (`default_rng(42)`): **KEEP** iff `Delta <= -1.0 meV` and 95% upper bound `< 0`, else **NULL**.
