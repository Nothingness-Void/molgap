# Full-capacity independent SSWL 100K

The [accepted width-16 screen](../pcqm_sswl_100k_20261201/decision.md) found
a −11.96 meV pass-60 benefit for the second bond-local axis. Test whether it
survives near-matched capacity at seed 42.
Use six pre-LN residual blocks with width-128 diagonal node and virtual-node
states and width-24 ordered pair states. Each layer pools graph context,
broadcasts diagonal and virtual context back to ordered pairs, and aggregates
bond neighbors along the first axis. The dual arm also aggregates along the
second axis. The control widens its pair FFN from 48 to 60 to compensate.
Use a per-molecule DropPath rate of 0.10 in both arms.

Use the pinned Kaggle2 mirrors of the accepted experiment. Train on rows
0–99,999 from `kaseichou/pcqm4mv2-ogb-fixed-100k-v1` and evaluate on
500,000–549,999 from `kaseichou/pcqm4mv2-ogb-fixed-500k-scnet-v1`. Use
topology and OGB atom and bond features to predict the B3LYP gap in eV.
Use FP32, batch 128, 60 complete passes per arm, MAE, fused AdamW with LR
0.001 and weight decay 0.05, four-pass linear warmup then cosine decay,
and EMA 0.999. Use the same training row order across arms.

The primary endpoint is dual minus single pass-60 EMA development MAE with a
95% paired row-bootstrap interval (2,000 resamples, seed 42). Support requires
the entire interval below zero. Report best EMA MAE and whether the dual arm
reaches 140 meV or lower at pass 60, the upper edge of the 134–140 meV 100K
strong-backbone reference tier.
Test whether a 50:50 pass-60 blend lowers GPT-T MAE using an accepted 100K
checkpoint's predictions on these exact rows, with source order and target
provenance verified. The previous search found no aligned 100K GPT-T
predictions, so record this endpoint as unavailable until an aligned replay
exists. Use only the declared training and development roles.

Submission gates are two complete local train/dev passes per arm with
finite gradients and falling training MAE, peak reserved CUDA memory below
10 GB, parameter counts in [2M, 10M] within 5%, and both permutation and
padding differences below 1e-5. Multiply the slower local pass time from
each arm plus per-pass checkpoint overhead by 60 and 3, with setup time
included, to project one T4 session of at most eight hours.
