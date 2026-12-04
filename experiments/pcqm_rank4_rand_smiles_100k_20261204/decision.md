# Blueprint Rank #4: 16-layer randomized-SMILES pure sequence Transformer at 100K

**STOP · NEGATIVE_UNDER_CONTRACT (`permanent_stop: true`).** All four arms failed the preregistered `<= 155.0 meV` accuracy gate and crossed the `> 165.0 meV` permanent-stop threshold on the 50K development set `[500000, 550000)`. Signed-residual Pearson correlations against 500K GPT-T and DeMol were low (`0.294–0.366`), but only because pure-sequence MAE was ~2.6x worse than 500K graph/cell encoders; adding the winning arm `B_rand_rope` to 500K DeMol + GPT-T received weight `0.0003` (`+0.0014 meV` 5-fold OOF delta).

| Arm | Position | SMILES view | Pass-60 EMA 50K MAE [95% CI] (meV) | rho (GPT-T) | rho (DeMol) | Arm wall (s) |
|---|---|---|---:|---:|---:|---:|
| `A_canon_rope` | RoPE | 100% canonical | 295.614 [293.344, 298.093] | 0.321 | 0.302 | 3303.979 |
| `B_rand_rope` | RoPE | 20% canon / 80% rand | **265.259 [263.057, 267.635]** | 0.366 | 0.351 | 4191.478 |
| `C_rand_sin` | Sinusoidal | 20% canon / 80% rand | 300.293 [297.857, 302.926] | 0.311 | 0.294 | 3620.560 |
| `D_canon_sin` | Sinusoidal | 100% canonical | 305.582 [303.115, 308.066] | 0.307 | 0.294 | 2839.091 |

Kaggle 1 (`nothingnessvoid/molgap-r4-rand-smiles-t4x2-100k-20261204` v2) ran on two Tesla T4 GPUs (`["Tesla T4", "Tesla T4"]`) in 2.170 h wall (7,812 s max lane: GPU 1 `B_rand_rope + C_rand_sin`; GPU 0 `A_canon_rope + D_canon_sin` 6,143 s; 2.17 GPU-h billed). All four arms completed 60 passes with zero non-finite losses, flat host RSS (1.57–1.59 GB), VRAM peak 3.49–3.79 GB, and verified prediction SHA-256 digests. Full RTX 5060 FP16 replay reproduced all four pass-60 EMA dev MAEs to `<= 0.0017 meV` (mean per-row diff `0.086–0.110 meV`).

| Contrast | ΔMAE [95% CI] (meV) |
|---|---:|
| `B − A` (augmentation under RoPE) | −30.355 [−32.265, −28.571] |
| `C − D` (augmentation under sinusoidal) | −5.289 [−7.285, −3.245] |
| `B − C` (RoPE vs sinusoidal, randomized) | −35.034 [−36.943, −33.234] |
| `A − D` (RoPE vs sinusoidal, canonical) | −9.968 [−12.003, −7.718] |
| Augmentation main effect | −17.822 [−19.301, −16.440] |
| Positional-encoding main effect | −22.501 [−24.073, −20.905] |
| Super-additive interaction `(B − A) − (C − D)` | −25.066 [−27.797, −22.439] |

Paired percentile bootstrap used 2,000 resamples (seed 42). Pure-sequence SMILES Transformers are closed permanently with zero 500K or full-scale spend released. Verified numbers live in [analysis_report.json](analysis_report.json) and [inspection_summary.json](evidence/inspection_summary.json); failure-mode attribution lives in [attribution.md](attribution.md).
