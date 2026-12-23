# Does polar H still beat a chain whose front has the H auxiliary targets? (500K; frozen 2026-12-24, before any result)

## Question

The recorded full-scale two-stage model (81.25 meV) used a front trained with hydrogen auxiliary targets
(`pcqm_tgt_m1_full_hreg_ims_20261205`: heads T1-T4, stripped at export). The 500K polar-H node chain was compared
only with a heavy chain whose front had no hydrogen information. Is the polar-H chain still better when the heavy
front has the auxiliary targets? The answer gates a full-scale polar-H retrain.

Lookup before registration: RML (`lookup --mechanism hydrogen`, `hreg`, `polar H node`; `--term hydrogen`) and a
grep of all branches found no 500K comparison of the two. H auxiliary heads were trained at 100K (-1.25 meV,
`tgt-m2-h-feed-100k-20261205`) and at 3.25M; `pcqm_c1_polar_lambda_500k_20261223/decision.md` says "Not measured".

## Arm `hreg` (seeds 43 and 44)

| Stage | Recipe | Difference from the stored heavy lane of the same seed |
|---|---|---|
| M2 | none: the stored heavy `M2_sigma015/final_ema.pt` (weight hash checked) | - |
| Front | `polar_chain.py --stage m1 --init-seed S` (M1_molmean, 35 passes, engine seed 42, batch 256, lr 1e-3, FP32), no `--polar-h` | heads T1-T4 and their loss, weight 1.0: `ce + 0.3 T1 + 0.3 T2 + 0.1 T3 + 0.1 T4`, code of the full-scale trainer; compiled forward |
| Export | final EMA without the 16 head tensors | pure 2D, strict `TGTNet("m1")` |
| C1 | `polar_chain.py --stage c1` (C1_exrbf_frozen, 20 passes, `lambda_denoise` 0.5) | the hreg front; compiled forward |

H targets: `build_h_sidecar_full.py --stop 500000` on the official train SDF prefix, bound to the 500K heavy DFT
sidecar. Before the first pass, the H count per heavy atom must equal the topology's H-count feature. Inference is
pure 2D.

## Rule (`score.py`; dev rows [501000, 550000), K=1, final EMA)

- **Primary:** per-molecule |error|, stored polar C1 (weight 0.5, same seed) minus the hreg chain, averaged over seeds
  43 and 44; `block_bootstrap_widest` 95 % interval. **GO** (for full-scale polar H) only if the point estimate is
  below 0 and the interval excludes 0; otherwise **NO_GO**.
- Reported beside it, no decision: hreg chain minus stored heavy chain (what the auxiliary targets buy alone at
  500K), stored polar minus stored heavy, and each seed.
- A lane without 35 front and 20 C1 passes is INCOMPLETE: resume, do not judge. A non-finite loss stops it:
  INCONCLUSIVE. Fixed endpoint only; no early stop and no snapshot choice from curves.

## Limits, stated before the run

- hreg runs compiled on the local RTX 5060 (torch 2.7.1); both comparators were eager on Kaggle T4. Compile alone
  measured +0.16 meV [-0.29, +0.59] once (`pcqm_fast_backbone_500k_20261223`, C1 only); it was not measured for M1.
- Two seeds; the interval covers dev-row sampling, not init, platform or kernel noise. One polar seed pair can swing
  by about 0.5 meV (`pcqm_polar_h_replicate_500k_20261216`).
- The auxiliary targets at 500K are not the full-scale front: that one had 60 passes, batch 1024, lr 2e-3,
  EMA 0.996, TF32. A 500K result does not measure the gain at 3.25M.
- Dev rows have been read many times in this project. No sel-row inference here.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. The H builder reads the SDF only up to row
500000. No row >= 3,250,000 (tail holdout), no official valid or test row is read or built. Nothing is uploaded.

## Cost, order and resume

Local only, through `platforms/local/local_sched.py`, one GPU job at a time, `training_workers` 0: smoke, front 43,
C1 43, front 44, C1 44, each `--after` the one before. About 5 h of card time (estimate, not measured). The scheduler
starts a GPU job only while the card holds less than 3000 MiB. Every stage checkpoints each pass; the same command
resumes it.

## Checks

- `smoke.py cpu` (before queueing): stored heavy M2 weight hashes; H counts on 1,000 train rows; finite loss with
  gradients on all four heads; seeds 43 / 44 give different backbones; strict load of the stripped front.
- `smoke.py gpu` (first job; the long jobs wait for it): compiled front with pause and resume, export, compiled C1
  from that front.
- `score.py --step check` reproduces stored polar 89.752 / 91.000 meV (heavy 91.547 / 91.458).
