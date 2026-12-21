# Decision (2026-12-21): ADOPT (`POSITIVE_UNDER_CONTRACT`)

Full-scale (3.25M rows) independent-M2 C1 ensemble test, trained on Google Colab L4 across two accounts (2026-12-19 to 2026-12-21) and scored once offline on the local RTX 5060 under the prospective rule frozen in [protocol.md](protocol.md) before any member training.

**Verdict: `ADOPT` (`POSITIVE_UNDER_CONTRACT`).** The equal-weight three-model ensemble (registered C1 K=8 plus Member 1 and Member 2) achieves **79.2013 meV** on `tail_holdout_v1` (128,606 rows, pure 2D inference), beating the registered C1 alone (**81.2486 meV**) by **-2.0473 meV** (paired bootstrap 95% CI `[-2.1919, -1.9076]` meV, 2,000 draws, seed 0), clearing the frozen `ADOPT` threshold (`<= 79.75` meV, >= 1.5 meV gain) by **0.55 meV**.

## Frozen Rule Verification

| Model / Ensemble | K=8 MAE (meV, primary) | K=1 MAE (meV, report only) | Delta vs Registered C1 (meV) | Status |
|---|---:|---:|---:|---|
| Registered C1 (`backbone_init_seed=42`) | 81.2486 | 81.356 (prior record) | reference | reference (`81.249`) |
| Member 1 (`backbone_init_seed=43`) | 81.3343 | 81.4321 | +0.0857 | within sanity band `[79.249, 83.249]` |
| Member 2 (`backbone_init_seed=44`) | 81.4077 | 81.5268 | +0.1591 | within sanity band `[79.249, 83.249]` |
| Members-only equal ensemble (report only) | 79.7957 | — | -1.4530 | report only |
| **3-model equal ensemble (primary)** | **79.2013** | — | **-2.0473** | **`ADOPT` (`<= 79.75`)** |

- **Sanity band**: both new members reproduce the registered C1 single-model accuracy within `+0.09` and `+0.16` meV (band `+-2.0` meV).
- **Frozen weights & inputs**: both members share the exact frozen full-scale M1 front (`e8fbc0b7...`, `m1_unchanged: true` across all 20 Stage 3 passes and offline scoring) and the minus-tail 3.25M store (`d0917519...`). Only `backbone_init_seed` changed (`42 -> 43, 44`).
- **Role hygiene**: `tail_holdout_v1` (rows `[3,250,000, 3,378,606)`, manifest hash `f111ebbb...`) was scored once per final C1 EMA checkpoint; no checkpoint selection, weight tuning, or rerun occurred. `development`, `official_validation`, `test_dev`, and `test_challenge` are untouched.

## What Ran and Measured Cost

- **Training recipe (both members)**: Stage 2 M2 pretraining (50 passes, noisy DFT distances `sigma=0.15`, batch 1024, TF32, cosine LR to `1e-6`) followed by Stage 3 C1 Expected-RBF fine-tuning (20 passes, lr `5.5e-4`, batch 1024, EMA `0.996`) on Google Colab NVIDIA L4 (standard). T4 was never used.
- **Measured training compute**:
  - Member 1: Stage 2 `13.6111 h` (50 passes, mean `980.0 s/pass`, in-sample clean-DFT sanity `38.16 meV`) + Stage 3 `7.2292 h` (20 passes, mean `1301.3 s/pass`, in-sample K=8 sanity `69.30 meV`) = **`20.8403` L4 device-hours** (~64 CU including session setup and restarts).
  - Member 2: Stage 2 `13.6136 h` (50 passes, mean `980.2 s/pass`, in-sample clean-DFT sanity `38.86 meV`) + Stage 3 `7.3065 h` (20 passes, mean `1315.2 s/pass`, in-sample K=8 sanity `68.93 meV`) = **`20.9201` L4 device-hours** (`63.05 CU` measured from account balance delta `199.99 -> 136.94 CU`).
  - Total Colab spend: ~127 CU, well below the 230 CU budget cap. Both Colab accounts confirmed `0` active runtimes and `0.00 CU/hr` burn after retrieval.
- **Offline scoring (local RTX 5060)**: `0.2611 h` (`15m40s` total for Member 1 K=1/K=8, Member 2 K=1/K=8, and `score_ensemble.py`; K=8 latency `2.97 ms/mol`, K=1 latency `0.38 ms/mol`).
- **Evidence**: tracked JSON reports and provenance under `evidence/` (`evidence/tail_eval/verdict.json`, `member1_report.json`, `member2_report.json`, `checkpoint_hash_verification.json`); checkpoints and prediction tensors retained locally under `D:/molgap-artifacts/full-indep-members-20261219/`.

## Attribution and Limits

- **Mechanism confirmed at full scale**: Independent Stage 2 M2 pretraining (via distinct `backbone_init_seed`) transfers the 500K diversity gain cleanly to 3.25M rows, producing `-2.05 meV` for a 3-member equal-weight ensemble (and `-1.45 meV` for the 2-member pair) with zero architecture changes and a shared frozen M1 front.
- **Limits**:
  - This run changes `backbone_init_seed` and retrains Stage 2 + Stage 3 from scratch; it does not isolate init seed from independent Stage 2 optimization noise, nor does it test training independent M1 fronts.
  - Registered C1 (`seed 42`) was previously scored on `tail_holdout_v1` without a pre-registered rule; here it is fixed as a constant member with equal `1/3` weight, and the two newly trained members alone already reach `79.7957 meV`.
  - `official_validation` and `test` remain untouched; any official-validation read or additional full-scale members require separate user authority and budget approval.

## Consequence

Independently pretrained M2 backbones are adopted as the validated full-scale ensemble route for Track B C1. Track A is unaffected. Further full-scale members (e.g., expanding to 5 members or pairing with independent M1 fronts) or any official-validation evaluation require explicit user approval.
