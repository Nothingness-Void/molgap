# Protocol: Speed v2 Infrastructure Parity, Precision, VRAM & Compile-Cache Verification (2026-12-24)

Infrastructure-only verification (`NO_TRAIN`, no accuracy claim, no default trainer changed).
All runs strictly read training prefix rows `[0, 50000)` only. Development, selection,
`tail_holdout_v1`, `official_valid`, `test_dev`, and `test_challenge` are never read.

## Upgrades Implemented in `experiments/pcqm_speed_v2_20261224/`

1. **`fast_backbone_v2.py` — True half-precision residual stream (`bf16` / `fp16`) + selective FP32 guards**:
   - Eliminates the per-block `.to(FP32)` residual cast trap in `fast_backbone.py` while keeping
     attention softmax, pair softmax, `pair_update_norm`, readout, pair logits, CE, ExpectedRBF features,
     and EMA strictly in FP32 (`bond_sum_fp32` kept on FP16/FP32).
2. **`fast_backbone_v2.py` — Sync-free static-mask pair ops + cached `uint8` SPD + deferred finiteness check**:
   - Cached upper-triangular index tables remove `.nonzero()` GPU->CPU syncs in `pair_index` / `DistanceInput`.
   - `index_add_` molecule-mean CE removes `torch.bincount`.
   - Direct channels-last `delta_cl` removes `(B, P, N, N)` permute + `F.pad`.
   - Once-per-batch cached `uint8` SPD removes 2x shortest-path recomputation in C1.
   - `DeferredFiniteChecker` replaces per-step `.item()` sync (3,174 drains/pass at 3.25M).
3. **`fast_backbone_v2.py` — Width-selective micro-batching (`width >= 21`, `2x` split, exact `valid_mol` weights)**:
   - Targets only the widest `1.35%` of 3.25M polar-H batches (incl. `848x30`, which accounts for `47.7%`
     of all quadratic padding waste and the `15.3/15.6 GB` T4 VRAM cliff).
4. **`fast_backbone_v2.py` — Frozen-M1 half-precision forward (`@torch.no_grad()` + autocast) inside C1**.
5. **`fast_backbone_v2.py` — Staged CUDA-graph warmup (`capture_all_staged`)**:
   - Fixes the interleaved global-pool vs private-pool OOM bug in `static_step.py:capture_all` by running
     all warmup steps and `torch.cuda.empty_cache()` before creating `self.pool` and capturing graphs.
6. **`fast_backbone_v2.py` — Persistent Inductor / Triton compile cache (`configure_compile_cache`)**:
   - Sets `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `TORCHINDUCTOR_FX_GRAPH_CACHE=1`.
7. **`fast_polar_infer.py` — Vectorized `polar_h_2d_fast` + Shared-M1 Multi-Member Batched Inference**:
   - Replaces nested Python molecule/H loops & unused `pos` allocations with vectorized NumPy (`bit_exact`).
   - Runs frozen M1 ONCE per draw across all N C1 members (`N*K -> K` M1 passes), streams packed `bs=256`
     batches without building PyG `Data` lists, and removes per-batch `torch.cuda.synchronize()`.

## Verification Gates

- **Gate 1 (CPU float64 parity + 50K vectorized polar-H exactness)**:
  - `polar_h_2d_fast` bit-identical to `polar_chain.add_polar_h` on 50,000 train rows.
  - FP64 sync-free `m1`, `m2`, `c1` and `2x` micro-batch gradient relative norm `<= 1e-6` (`<= 1e-11` pure FP64).
- **Gate 2 (Local RTX 5060 GPU parity, VRAM & speed via `local_sched.py`)**:
  - Real 500K accepted M1/M2/C1 weights, dropout off: FP32 sync-free `grad rel_norm <= 1e-4`;
    true BF16/FP16 residual `grad cos >= 0.999` (target `>= 0.9999`), `0` non-finite values.
  - Shared-M1 3-member K=8 FP32 inference matches 3x separate runs within `<= 1e-3 meV`.
  - Measure real step ms & peak VRAM across all variants, wide-batch `2x` micro-batch split, and
    staged vs interleaved CUDA-graph capture.
- **Gate 3 (Linux Cloud T4 / L4 compile + cache + shuffled B=1024 polar-H stress, awaits user approval)**:
  - Run `t4_l4_cloud_bench.py` on Kaggle T4 (FP16 vs FP32 compiled) or Colab L4 (BF16 vs TF32 compiled):
    verify `peak_reserved <= 13.5 GB` on T4 shuffled B=1024 with `w>=21` micro-batching, warm cache
    `first_step_seconds < 45 s`, and incremental step speedup `>= 1.15x` over `fast_backbone` FP32 compile.
