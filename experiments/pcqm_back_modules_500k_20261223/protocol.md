# Two zero-initialised modules on the C1 back end (500K, frozen 2026-12-23, before any result)

Question: does either module lower the dev Gap error of C1 (the distance-fed GPT-T back, `pcqm_tgt_stage3_exrbf_500k_20261206`)?

## Arms (one dual-T4 kernel, one card each)

Both are the accepted C1 finetune unchanged (frozen M1, stored M2_sigma015 start, Expected-RBF input, seed 42, batch 256,
20 passes, FP32, final EMA, K=1) plus one module whose output layer starts at zero (`modules.py`, module init seed 42).
Block numbers are 1-based.

- **msgfilter** (distance-filtered messages): on the input of blocks 1, 3, 5, 7, 9, 11, each atom receives the mean over the
  other atoms of `down(LN(node_j))` (rank 64) multiplied channel by channel by a linear filter of the pair's 66 front features
  (expected RBF, entropy, std / 2), mapped back to 256 channels. +227,328 parameters.
- **triangle** (triangle update): after blocks 3, 6 and 9, a gated outgoing + incoming triangle multiplicative update on the
  atom-atom pair state, hidden 16. +16,032 parameters (hidden 32 was shrunk by the cost rule below).

## Control

The stored 500K C1 (arm C1_exrbf_frozen, Kaggle dual T4, FP32, seed 42): 91.676 meV on [500000, 550000), 92.005 meV on
[501000, 550000). Not retrained. `score.py` requires equal norm, data manifests, M1, M2 start and parent source hashes.

## Rule (`score.py`; dev rows [501000, 550000); delta = arm minus control per molecule; `block_bootstrap_widest`, blocks 500, 1000, 2000)

Per arm: **CONTINUE** if delta <= -1.0 meV **and** the 95 % upper end < 0; else **STOP_C1_ONLY**. A stop closes only the
C1-only version of that module (module added in the C1 finetune on top of an M2 that never saw it); it says nothing about
the module in M2 pretraining, the front, or full scale. A CONTINUE needs a second seed before any claim. An arm without 20
passes is INCOMPLETE (resume, do not judge). A non-finite loss stops it: INCONCLUSIVE. No early stop and no snapshot choice.

Report only: pass time against the control's log (different kernel, so weak), residual correlation with the control, RMS of
the added output weights in the final EMA (if they stayed near zero the arm is untrained, not negative).

## Cost rule (decided before the push, then fixed)

A module whose paired full training step costs more than about 1.1 x the plain back is shrunk first (triangle: hidden 16).
Measured on the local RTX 5060, batches of 256 across the size range, plain and changed back alternating
(`evidence/local_checks.json`): msgfilter **1.07 x** (back without the frozen front 1.10 x); triangle hidden 32 **1.24 x**
(1.33 x), so it was shrunk; triangle hidden 16 **1.13 x** (1.18 x), kept at "about 1.1". No T4 figure exists before the run.

## Limits, stated before the run

- One seed per arm, two arms screened. The intervals cover dev-row sampling only, not training-seed or GPU nondeterminism
  (earlier same-seed reruns: about 0.4 meV).
- The control ran in another kernel (same account, kaggle3, same card type and data).
- Priors point below the bar: triangle update in the 500K front -0.15 meV; low-rank triangle pair update in GPT-T 500K
  -0.66 meV (with pair-to-node feedback at 100K -2.59 meV, below its gate); two C1-only structure and recipe bundles
  +0.07 and +0.32 meV; a multiplicative pair value on the K1 backbone at 100K, the nearest relative of msgfilter, +1.06 meV.
- No earlier run of either module on the distance-fed C1 back was found (RML lookup and levers, `experiments/`,
  `git log --all`, `D:/molgap-artifacts`, the newarch research notes).

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000, official valid or test is read.
Inference is pure 2D.

## Checks before the push (`check.py`)

`cpu`: step 0 equals the unchanged model (eval and train mode); at step 0 only the zero output layers get a gradient and after
one update every added weight does; the matmul triangle equals the einsum prototype; control identity matches. `smoke`: two
short passes with a pause and a resume through finalize, peak VRAM on the widest batch, paired step times.
