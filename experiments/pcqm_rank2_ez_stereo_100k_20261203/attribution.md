# Mechanical attribution

| Field | Finding |
|---|---|
| RML failure mode | `below_gate` (mechanism-specific E/Z slice and 31-family matched contrast gates failed against all three controls; 3/9 scientific gates passed). |
| Matched exposure | All four arms shared the frozen FP32 backbone initialization, seed 42, 100,000 training rows `[0, 100000)`, 50,000 dev rows `[500000, 550000)`, 60 passes, and 23,700 AdamW updates (zero AMP/GradScaler skips; 480/480 sampled gradient checks finite per arm; 4/4 finite checkpoints). B/C/D added exactly 192 trainable parameters. |
| Live train MAE | Pass 1 -> 60 in eV: A 0.459 -> 0.070, B 0.462 -> 0.070, C 0.466 -> 0.069, D 0.480 -> 0.070. |
| Specificity dissociation | `C_real_ez` improved overall 50K dev MAE by −2.196 / −1.959 / −1.360 meV vs A/B/D (all three 95% CIs `< 0`), yet failed on the 4,062 E/Z rows (all three 95% CIs crossed 0) and scored slightly worse on the 31 matched E/Z stereoisomer contrasts (281.485 vs 278.654–279.392 meV, sign accuracy 16/31). |
| Mechanism | `insufficient_evidence` for why `C_real_ez` lowered MAE on the ~45.9K non-E/Z molecules (single seed; possible trajectory/regularization perturbation); clear negative evidence for learned cis/trans stereoisomer separation under this 192-parameter pair-injection design at 100K. |
| Disposition | Stop the Rank #2 ligand relative E/Z stereo pair-injection branch at 100K; no 500K promotion released. |
