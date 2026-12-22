# Two back-end questions at 500K on one dual-T4 kernel (frozen 2026-12-23, before any result)

## Arms (both seed 42, batch 256, 20 passes, FP32, frozen front, K=1 headline, final EMA)

- **demol3d_exrbf** (`demol_exrbf.py`). DeMol3D stage-2 weights (`D3_full`, file sha256 `c71201bd...6ded`, Gate 2 PASS)
  finetuned behind the accepted M1 with C1's Expected-RBF input instead of sampled distances. The DeMol3D stage-3 recipe
  is otherwise unchanged (lr 2.75e-4, denoise weight 0.125; C1 uses 0.5). Input change only: expected 32-centre RBF, two
  zero-initialised columns (entropy, std / 2) on every RBF consumer, cutoff bias log E[w(d)].
- **half_front** (`half_c1.py`). The unchanged C1 behind the half-size front (8 layers x 216, 3.00M against 5.87M; file
  sha256 `198a7d5a...6ea`) instead of M1. Same stored M2_sigma015 (`00165a4e...6e68`), same seed, same platform.

## Control

The stored 500K C1 (`pcqm_tgt_stage3_exrbf_500k_20261206`, arm C1_exrbf_frozen, Kaggle T4, FP32, torch 2.11.0, seed 42):
91.676 meV on [500000, 550000), 92.005 meV on [501000, 550000). Not retrained. `m2s42` of the independent-M2 job is not a
control: its M2 was pretrained again and differs.

## Rules (score.py; dev rows [501000, 550000); delta = arm minus control, per molecule; `block_bootstrap_widest`, blocks 500, 1000, 2000)

- demol3d_exrbf: **BEATS_C1** if delta <= -1.0 meV and the 95 % upper end < 0; else **DOES_NOT_BEAT_C1**. A BEATS result
  needs a second seed before any claim.
  Report only: delta against the stored DeMol3D sampled-distance run (seed 42, K=1; isolates the input change), and the
  equal-weight mean with C1 against C1.
- half_front: **NON_INFERIOR** if the 95 % upper end < +0.5 meV; **INFERIOR** if the lower end > +0.5 meV; else
  **NOT_RESOLVED**. A point estimate under 0.5 alone is not non-inferiority.
- An arm without 20 passes is INCOMPLETE (resume, do not judge). A non-finite loss stops it: INCONCLUSIVE.
- No early stop, no snapshot choice from curves.

## Limits, stated before the run

- The intervals cover dev-row sampling only, not training-seed or GPU nondeterminism. One seed per arm.
- The demol3d arm differs from C1 in back architecture, pretraining and denoise weight, not only in distance input.
- Pass times are reported, not judged: each arm shares the kernel with the other.
- The half front was trained on an RTX 5060, M1 on a Kaggle T4. Its distance error was at or below M1's on dev.
- Nearest earlier run: `tgt-spd34-500k-20261208` stage 3 control (a different small front, `S1_smallA` 3.07M, plus the
  same M2, on the RTX 5060) scored 91.293 on [500000, 550000). It was never closed.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000, official valid or test is
read. Inference is pure 2D.

## Checks before the push (`check.py`, local RTX 5060)

`front`: the half front reproduces its stored mode distance MAE and cross-entropy. `demol`: one-hot probabilities give the
original DeMol3D's output; argmax zero-shot reproduces Gate 2's 108.108 meV. `smoke-half`, `smoke-demol`: short runs to the
finalize files, and for arm 1 a pause and a resume.
