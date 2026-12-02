# Full-scale DeMol-CIN fusion decision

**KEEP.** Equal-weight DeMol + GPT-T s42 scored **83.932448 meV** versus **85.349340 meV** for GPT-T s42 + s43. The difference was **-1.416892 meV**, with a paired 95% percentile interval of [-1.612973, -1.222384] meV. The [pre-registered gate](protocol.md) requires a difference of −1.0 meV or lower and a 97.5th-percentile upper bound below zero. The frozen scorer used 2,000 paired row bootstrap samples with NumPy `default_rng(42)`. The replayed reference differs from the registered 85.349343717 meV by -0.000003405 meV, within the scorer's 0.0001 meV tolerance.

DeMol alone scored **85.943554 meV** on 128,606 rows, in the `good` band in the [pre-registration supplement](preregistration_supplement.md). The mean of the four GPT-T single-model MAEs was 87.938321 meV. Signed-residual Pearson correlations with DeMol were **0.877998** for GPT-T s42 and **0.884626** for S1 P1 s42.

The pre-registered fusion comparison passed. A second seed or official-validation read requires user authorization.

## Equal-weight tail ensembles

Seed labels refer to full GPT-T models. P1 is full S1 P1 s42.

| Members | Use | MAE (meV) |
|---|---|---:|
| DeMol + s42 | primary | 83.932448 |
| DeMol + P1 s42 | descriptive | 83.489638 |
| s42 + s43 | reference | 85.349340 |
| DeMol + s42 + P1 s42 | descriptive | 83.057352 |
| DeMol + s42 + s43 | descriptive | 83.388271 |
| s42 + s43 + s44 + s45 | reference | 83.992201 |
| DeMol + s42 + s43 + s44 + s45 | descriptive | 83.020269 |
| DeMol + s42 + s43 + s44 + s45 + P1 s42 | descriptive | 82.745865 |

Compared with the four-init GPT-T reference, the five-member MAE changed by -0.971932 meV and the six-member MAE changed by -1.246336 meV.

## Run and scoring verification

- IMS job `2260602.ccpbs1` resumed job `2245781.ccpbs1` from the pinned pass-7 checkpoint. Verified passes 1–7 against the predecessor capture and checkpoint, then passes 8–60 against the retrieved log and final checkpoint. All seven outputs matched worker hashes. The 380,820-step pass-60 primary EMA matched the final checkpoint's EMA tensor hash. [Retrieval evidence](evidence/retrieval_verification.json)
- Trainer wall time was **44,988.4 s** cumulative and **39,497.4 s** for job 2260602. The job tracked **1,908,563,968 bytes** peak process RSS and **5,504,713,728 bytes** peak allocated CUDA memory. The predecessor's pass-7 summary recorded **30,062,571,520 bytes** peak process RSS and **5,501,918,208 bytes** peak allocated CUDA memory. The IMS group had **470,543 points** remaining at 2026-12-02 11:01:21 JST.
- One local pass scored source indices **3,250,000–3,378,605**, in order, using pure-2D `DeMolCIN(drop_path=0.10)` in FP32 eval mode with TF32 disabled. Predictions are float32 eV, with the run's frozen transform computed in float64 before saving. All 128,606 predictions were finite. Topology shard SHA-256s, exact row indices, and exact targets matched the tail and saved reference receipts. Official validation and test roles were unopened. [Evaluation evidence](evidence/tail_eval.json)
- Predictions and metadata are at `D:/molgap-artifacts/tail_holdout_predictions/demol_full_bf16_b512_r3_s42_tail.npy` and the adjacent JSON. The scoring script and saved `candidate_for_fusion.pt` are archived at `D:/molgap-artifacts/retrieved/pcqm-demol-full-bf16-b512-20261201-r3-s42-tail-analysis`. The frozen scorer can replay the gate from saved predictions. [Fusion evidence](evidence/fusion_verdict.json)
