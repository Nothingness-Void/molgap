# Independent PPGN 100K paired screen

Does Maron et al. Eq. 6 channel-wise matrix multiplication reduce PCQM4Mv2
gap MAE relative to matched separable row/column mixing? This screen isolates
the mixer from the shared embeddings, model capacity and optimization.
[Primary paper](https://arxiv.org/abs/1905.11136).

Train on source indices 0–99,999 from Kaggle1's accepted 100K v4 snapshot
(manifest SHA-256 `1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d`).
Use only its training shards. For dev indices 500,000–549,999, open only the
development shard of Kaggle1's accepted 500K v3 snapshot (manifest SHA-256
`630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`).
Verify both manifests, every opened shard hash, exact ordered source indices
and the exclusive 550,000 ceiling. Consume OGB categorical atoms and bonds,
topological distances and gap labels. Local smoke uses the same cohorts.

Both arms use six residual blocks, width 16, masked channel MLPs, LayerNorm,
and diagonal/off-diagonal means. The candidate uses channel matrix products
scaled by 1/N. The control uses row mean times column mean. Both use
the same initial tensors, seed-42 per-pass batch order, batch size up to 128,
FP32, L1 training, fused AdamW (peak LR 0.002, weight decay 0.01, one-pass
warmup, cosine to zero), and per-update EMA 0.999 over 60 passes.

Primary effect is candidate minus control EMA dev MAE at pass 60. Report
the same effect at equal elapsed training time using the latest completed
pass of each arm at the shorter arm's pass-60 time. Also report each arm's
best EMA dev MAE and pass. A candidate win in both primary comparisons
justifies replication. A non-win at either gate fails this screening criterion.
Report incomplete pairs as inconclusive. This seed provides a screen for
follow-up, with no scale-transfer or desktop-promotion claim.

One private Kaggle1 T4 session. Preflight requires FP32 permutation and
extra-padding deltas below 1e-5, two finite RTX 5060 smoke passes with
decreasing training MAE, and a paired T4 estimate below six hours.
