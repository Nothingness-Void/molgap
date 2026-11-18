# GotenNet-3D at 100K: Protocol

2026-11-18 JST. Desktop-owned Track B pair (`nvoid912/molgap-gotennet-3d-100k-20261118-s42`).
- **Track**: **Generated-3D (`ETKDGv3+MMFF94s`) track** (`keep_geometry=True` on GPU1 `gotennet_3d` only; GPU0 `pair_update_norm` stays Pure-2D).
- Arms: `pair_update_norm` (same-job Pure-2D control from `gptrans.pt`) vs `gotennet_3d` (standalone 7-block CG-free E(3)-equivariant scalar/vector/traceless-tensor network with `geometry_valid` 2D fallback).

## Fixed Contract
- Split: `pcqm_fixed_100k_v1` (100K train, 50K internal development) + `pcqm_fixed_100k_pos_v1` (`ETKDGv3+MMFF94s` coordinates). Official validation and test roles remain sealed.
- Training: AdamW (`lr=1e-3`, `wd=0.05`, 4-pass warmup + 60-pass cosine), `batch_size=128`, FP32/no-TF32, EMA `0.999` + aux EMA `0.9999`, seed `42`, T4x2 one arm per device, `16200s` wall ceiling.
- Material gate: `gotennet_3d - pair_update_norm <= -3.0 meV` on selected EMA dev MAE and paired 2000-bootstrap 95% upper bound `< 0`.
