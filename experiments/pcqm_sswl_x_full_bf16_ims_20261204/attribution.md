# Mechanical attribution

| Field | Finding |
|---|---|
| RML failure mode | `below_gate` (standalone `tail_holdout_v1` MAE 92.562 meV missed the `<= 88.50 meV` gate by +4.062 meV; equal-weight 7th-seat addition gave −0.015 meV [−0.067, +0.037] against the `<= −0.50 meV` gate). |
| Matched exposure | Trained under the exact full-scale DeMol r3 contract: 3,250,000 rows `[0, 3250000)` streamed from the verified 65-shard IMS cache, 60 passes (380,820 steps), physical batch 512, BF16 autocast + TF32, fused AdamW `lr=0.002`, `wd=0.05`, 4-pass warmup + cosine to `1e-6`, primary EMA `0.996006`, seed 42, 6.759 A100-hours, flat host RSS 3.35 GB, peak VRAM 5.38 GB. |
| Scaling & capacity | Freeing `sswl_x` (10.86M params) from the 500K data bottleneck closed its overfitting gap (pass-60 train MAE 74.48 meV -> tail MAE 92.562 meV), yet standalone accuracy remained +6.62 meV behind DeMol (85.944 meV) and +4.62 meV behind GPT-T (87.938 meV) under identical training rows and budget. |
| Decorrelation vs accuracy | Signed-residual Pearson correlations (`0.8701` vs GPT-T s42, `0.8667` vs DeMol s42) were slightly lower than DeMol↔GPT-T (`0.8780`), confirming real mild architectural diversity. However, a +6.6 meV standalone MAE deficit mathematically overwhelms a ~0.01 correlation reduction at a 1/7 equal seat (−0.015 meV, CI crosses zero) and harms a 1/3 equal blend (+0.096 meV). |
| Mechanism | Dual-axis bond-local pair updates in SSWL lack both DeMol's explicit ring/cell hierarchy and GPTrans-T's full-pair global attention, capping asymptotic pure-2D accuracy ~5–7 meV above the incumbent frontier even at 10.86M parameters and 3.25M molecules. |
| Disposition | Permanently stop full-scale SSWL for PCQM4Mv2 Gap; no second seed, schedule tweak, or ensemble adoption released. |
