# S1 full-scale GPT-T + P1

One seed-42 initialization on official PCQM4Mv2 training indices [0, 3,250,000).
Compare the final EMA at pass 60 in pure-2D mode with the frozen deterministic
tail MAE mean of 87.938 meV across four single initializations (87.941, 87.846,
87.891, 88.075 meV). The November 30 council ruling, section 2 S1, and the
user's December 1 authorization govern this run.

- Δ ≤ −1.5 meV funds a second initialization, subject to separate execution authority.
- Δ > −0.5 meV closes the 3D-at-train family for 2D students.
- −1.5 < Δ ≤ −0.5 meV is INCONCLUSIVE. No retry or grid.

Use the full minus-tail GPT-T BondLocal pair-update-norm recipe with B1024,
TF32, AdamW, square-root LR scaling from 0.001, four warmup passes, 60 passes,
and update-scaled EMA (0.999^8). Each pass shuffles the full eligible range and
drops the incomplete batch, matching the reference. The run has 190,380 updates.
The training-only [P1 mechanism](../pcqm_gptrans_dft_input_p1_20261123/protocol.md)
keeps its 40/20/40 modality mix, RBFs, 0.2 Å coordinate noise and 0.1 distance
denoising loss. Both geometry and topology live in VRAM. The export retains
the final EMA backbone and consumes 2D inputs alone.

The CPU build aligns the pinned official training SDF to the same topology
shards as training. Sidecar records cover the authorized range exactly.
No development selection or protected-role access is part of this run.
The later offline tail score requires separately authorized access.
