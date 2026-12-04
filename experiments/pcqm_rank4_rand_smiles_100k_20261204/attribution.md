# Mechanical attribution

| Field | Finding |
|---|---|
| RML failure mode | `below_gate` (best arm `B_rand_rope` scored 265.259 meV [263.057, 267.635] against the `<= 155.0 meV` advance gate and `> 165.0 meV` permanent-stop gate; 117 meV worse than 100K graph baselines). |
| Matched exposure | All four arms shared 28,351,489 parameters, lossless 70-token SMILES vocabulary (0 UNK, 0 truncation), seed 42, 100,000 train rows `[0, 100000)`, 50,000 single-canonical dev rows `[500000, 550000)`, 60 passes, FP16 AMP + GradScaler (0 non-finite losses), and verified SDPA attention on two Tesla T4 GPUs. |
| Train/dev gap | Canonical-only arms heavily memorized string order (`A_canon_rope` pass-59 train 86.3 meV -> dev 295.6 meV, gap +209 meV); 80% SMILES randomization cut memorization and improved RoPE dev MAE by −30.355 meV (`B_rand_rope` pass-60 dev 265.259 meV), yet still remained >110 meV behind graph encoders that expose 2D bond topology directly. |
| Decorrelation vs utility | Low signed-residual correlations (`rho = 0.366` vs 500K GPT-T, `0.351` vs 500K DeMol) reflect high sequence-encoder error variance rather than complementary quantum-chemical signal: 5-fold OOF simplex blending of `B_rand_rope` with 500K DeMol + GPT-T gave `w = 0.0003` and `ΔMAE = +0.0014 meV` (95.553 vs 95.552 meV). |
| Mechanism | Without explicit 2D molecular graph adjacency / shortest-path inductive bias, a 16-layer pure SMILES sequence Transformer cannot recover ring closure and conjugated path structure accurately enough from 100K examples, even with RoPE and 80% SMILES randomization. |
| Disposition | Permanently stop pure-sequence SMILES Transformers for PCQM4Mv2 Gap; no 500K or full-scale follow-up released. |
