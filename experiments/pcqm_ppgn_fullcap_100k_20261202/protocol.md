# Full-capacity Independent PPGN on PCQM 100K

Test whether the full-capacity pure-2D PPGN lowers gap MAE versus a
parameter-matched separable control, approaches the historical 134–140 meV
100K strong-backbone tier, and improves a 50/50 blend versus GPT-T alone.
The [width-16 screen](../pcqm_ppgn_100k_20261201/decision.md) measured a
−8.04 meV pass-60 matmul effect at 17,633 parameters per arm.

Train on rows 0–99,999 from Kaggle1's fixed 100K v1 mount and develop on
rows 500,000–549,999 from its fixed 500K SCNet v1 mount. The entry verifies
manifest and shard SHA-256 values and exact source indices before use.
Inputs are OGB atom and bond categories and shortest-path distances.

The arms share six pre-LayerNorm residual PPGN blocks with pair width 160,
64 mixer channels and width-1024 diagonal MLPs. The diagonal updates hold
most parameters and run once per node. The arms share initial tensors,
seeded batch order, masked pair operations, and diagonal/off-diagonal mean
readout. Matmul contracts over aligned intermediate
nodes with 1/N scaling. The control substitutes the outer product of row and
column means. Both train on gap L1 in FP32 with batch up to 128, DropPath 0.10,
seed 42, fused AdamW at peak LR 0.002, weight decay 0.05, four-pass linear warmup,
cosine decay over 60 passes and per-update EMA 0.999.

Use pass-60 EMA predictions for the primary paired matmul-minus-control
MAE and the fixed 50/50 GPT-T blend. Report paired 95% percentile intervals
from 2,000 row bootstrap resamples with seed 42. Also report each arm's best
dev MAE and the paired result at the latest completed passes by the shorter
arm's pass-60 elapsed time. Retain ordered dev predictions at every pass.
Use the aligned frozen-transfer GPT-T reference and exact row/label checks
documented in the prior screen's [residual evidence](../pcqm_ppgn_100k_20261201/evidence/residuals.json).
Report distance to the historical tier as context, and use the aligned
cohort for direct model and blend comparisons.

Submit one private Kaggle1 T4 session only after GPU FP32 invariance
below 1e-5, two finite full-cohort RTX 5060 passes per arm with decreasing
train MAE, matching parameter counts within 5% and 2M–10M each, peak GPU
memory below 10 GB, and the slower pass per arm × 60 × 3 plus a five-minute startup allowance
remaining within eight hours. An incomplete pair is inconclusive.
