# Decision: Full-Scale 3.25M Universal Stage 1 Neural Distance Predictor (`M1+H-reg`, IMS A100)

- **Experiment**: `pcqm_tgt_m1_full_hreg_ims_20261205`
- **Verdict**: **`KEEP` (`DELIVERED_UNIVERSAL_STAGE1_FOR_325M`)**
- **Completed on**: `2026-12-06 05:10 JST`
- **Inference contract**: **100% pure-2D** (`final_ema.pt` strips all 16 `h_heads` keys and loads `strict=True` into canonical `TGTNet("m1")`).
- **Protected roles**: Trained strictly on rows `[0, 3,250,000)` (`shards 0000..0064`). `tail_holdout_v1` (`3,250,000..3,378,605`, shards `0065..0067`), `official_valid`, `test_dev`, and `test_challenge` were never read or scored.

## Summary of Measured Training & Retrieval Verification

- **Compute & throughput**: 1× A100 on IMS, `60/60` passes (`190,440` steps, `3,250,000` molecules/pass), ~`6.8h` wall time (`398.5 s/pass`), peak VRAM `13.57 GB`, peak RSS `2.44 GB`.
- **Training trajectory**: `train_loss` decreased smoothly `2.1061 -> 1.5011`; `heavy_ce` decreased `1.2306 -> 0.8660`; final `grad_norm = 0.7428`, final `lr = 1e-6`.
- **In-sample 50K train sanity check** (`seed=20261205`, strictly labeled `in_sample_train_sanity_only` — NOT a validation score):
  - `mae_ge4 = 0.3430 Å` (`2,050,377` pairs)
  - `ce_pair = 0.8746` (`4,802,792` pairs; notably higher/less memorized than 500K `M1_molmean`'s `0.7331` train `ce_pair`, confirming reduced overfitting at 6.5× data scale!)
  - `k8_spread = 0.1935 Å` (matches 500K winner `0.194 Å`, confirming healthy stochastic conformer diversity).
- **Artifact retrieval & integrity** (`D:\molgap-artifacts\tgt-m1-full-hreg-ims-20261205\retrieved\retrieval_verification.json`, `status: VERIFIED`):
  - `final_ema.pt` (`23,651,711 B`, SHA-256 `e8fbc0b7f22d5aa1be2e288ca099b71062e015bedbd4617200fa678bd5bdfb70`): `strict_load_tgtnet_m1 = true`, `stripped_h_keys = 0`.
  - `selected_model.pt` (`23,653,456 B`, SHA-256 `13ee060c89287bd840a5045248a8cfb6829b583dc62f769fa1324835fbbadf9e`).
  - `final_ema_with_h.pt` (`23,668,986 B`, SHA-256 `ab5fd877208c861f9636b5e2803c95ff6d6a745410413759e2c01ca6291ecafc`, `full_h_keys = 16`).
  - `run_provenance.json` (`3712b14a8ba6517e...`) and `in_sample_train_sanity_only.json` (`12a020282fbb81d8...`) verified.

## Scope & Next Actions

- This checkpoint (`final_ema.pt`, SHA `e8fbc0b7...`) is the universal frozen Stage 1 backbone for all 3.25M Stage 2/3 full-scale runs on IMS A100 after the `2026-12-07 09:00 JST` monthly maintenance window.
- Final out-of-sample evaluation will occur ONCE offline on `tail_holdout_v1` only after 3.25M Stage 2 + Stage 3 complete under a dedicated full-scale contract.
