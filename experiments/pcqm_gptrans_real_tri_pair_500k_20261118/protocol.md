# Real-Atom Triangle Pair Update at 500K: Protocol

2026-11-18 JST. Desktop-owned Track B pair (`nothingnessvoid/molgap-gptrans-real-tri-pair-500k-20261118-s42`).
Arms: `pair_update_norm` (same-job control) vs `real_tri_pair` (adds asymmetric low-rank real-atom triangle multiplicative pair update at layers 2, 4, 6, 8, 10 of `gptrans_t/2`, `rank=16`, excluding virtual node 0).

## Fixed Contract & 2-Segment Continuation
- Split: `pcqm_fixed_500k_v1` (500K train, 50K internal development). Official validation and test roles remain sealed.
- Init & Training: shared `gptrans.pt`, AdamW (`lr=1e-3`, `wd=0.05`, 4-pass warmup + 60-pass cosine, `234,360` steps), `batch_size=128`, FP32/no-TF32, EMA `0.999` (auxiliary EMA `0.9999`), seed `42`, T4x2 one arm per device.
- Two physical Kaggle sessions per run: `v1` pauses at step `156,240` (pass 40 of 60, `allocation_wall_limit_seconds=37800`).
- Pre-registered conditional `v2` gate: launch `v2` (`156,240 -> 234,360`) ONLY if Pass-40 same-pass EMA (`0.999`) delta (`real_tri_pair - pair_update_norm`) `<= -1.5 meV`; otherwise close as `STOP_FOR_COST`.
- Terminal material gate (if `v2` completes): `real_tri_pair - pair_update_norm <= -3.0 meV` on selected EMA dev MAE and paired 2000-bootstrap 95% upper bound `< 0`.
