# Polar-H nodes and H auxiliary heads together in the front (500K; frozen 2026-12-24, before any result)

## Question

The 500K polar-H node chain and the H auxiliary targets (heads T1-T4) have each been used alone. Does adding the heads
to the polar-H front lower the dev error of the adopted polar-H chain?

Lookup before registration: RML (`polar H nodes hydrogen auxiliary`), branch names, `experiments/*/{protocol,decision}.md`
and a grep of all refs for the head code in the polar / hreg experiments found no run of the combination.
`pcqm_c1_polar_lambda_500k_20261223/decision.md` says "Not measured".

## Arm `polar-hreg` (seeds 45 and 46; only the front changes)

| Stage | Recipe | Difference from the comparator |
|---|---|---|
| M2 | none: the stored polar `M2_sigma015/final_ema.pt` of the seed (file hash pinned) | - |
| Front | `polar_chain.py --stage m1 --init-seed S --polar-h OVERLAY` (M1_molmean, 35 passes, engine seed 42, batch 256, lr 1e-3, FP32) | heads T1-T4, weight 1.0: `ce + 0.3 T1 + 0.3 T2 + 0.1 T3 + 0.1 T4`, code of the full-scale trainer; compiled forward |
| Export | final EMA without the 16 head tensors | pure 2D, strict `TGTNet("m1")` |
| C1 | `c1_local.py` route: C1_exrbf_frozen, 20 passes, `lambda_denoise` 0.1, compiled | the new front |

**Targets and H nodes.** The distance CE covers every pair, H nodes included, as in the polar front. The added H
nodes get **no** T1-T4 target (not as first atom, partner, H-bond acceptor or pyramidalization centre). The targets
are built on the heavy atoms only (the first atoms of each molecule; counted by the node pointer from before the
overlay, not by element) against **all** hydrogens of the H sidecar, polar ones included. They are therefore the same
numbers the heavy-topology `hreg` front gets for the same rows.

H sidecar: `D:/molgap-artifacts/front-hreg-500k-20261224/h_sidecar` (rows [0, 500000), built by
`pcqm_front_hreg_500k_20261224`, read only). Head, store, export and objective code is that experiment's
`hreg_front.py`; this branch is based on it.

## Comparator

The stored local compiled polar C1 of seeds 45 / 46
(`D:/molgap-artifacts/c1-polar-lambda-20261223/local/polar-s45|s46`), dev 89.464 / 89.740 meV: same M2, same C1
recipe, front = stored polar M1 without the heads.

## Rule (`score.py`; dev rows [501000, 550000), K=1, final EMA)

- **Primary:** per-molecule |error|, new chain minus comparator, averaged over seeds 45 and 46;
  `block_bootstrap_widest` 95 % interval. **ADOPT** only if the point estimate is below 0 and the interval excludes 0;
  otherwise **NOT_ADOPTED**.
- Scored once, after both seeds. A seed without 35 front and 20 C1 passes is INCOMPLETE: resume, do not judge. A
  non-finite loss stops it: INCONCLUSIVE. Fixed endpoint only; no early stop, no snapshot choice from curves.

## Limits, stated before the run

- The comparator's fronts were trained eager on Kaggle T4 (torch 2.11); the new fronts run compiled on the local
  RTX 5060 (torch 2.7.1). The difference is therefore heads plus platform and compile for the front.
- Two seeds; the interval covers dev-row sampling, not init, platform or retraining noise (one polar seed pair can
  swing by about 0.5 meV). A small difference that excludes 0 may still be retraining noise.
- ADOPT says the heads help the polar chain. It does not show that the result beats the `hreg` chain on a heavy
  topology (seeds 43 / 44 there, 45 / 46 here), and it is not a 3.25M measurement.
- Dev rows have been read many times in this project.

## Execution path

Compiled forward (`fast_run.py --compile`). Whole-step CUDA-graph capture
(`pcqm_step_graph_20261223/static_step.py`) is **not** attached: it has no front loss with auxiliary heads and the
T1-T4 targets have data-dependent shapes; for C1 it is supported, but its measured net gain over compile was about
1.04x on a T4 (inside the timing spread), it reserves 1.2-1.9 GB more VRAM, was never run for a full schedule, and
the comparator ran compile only.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000. No row >= 3,250,000 (tail holdout), no
official valid or test row is read or built. Nothing is uploaded.

## Cost, order and resume

Local only, `platforms/local/local_sched.py`, priority 3 (below the `hreg` control, no dependency on it),
`training_workers` 0: smoke, front 45, C1 45, front 46, C1 46, each `--after` the one before. Every stage checkpoints
each pass; the same command resumes it.

## Checks

- `smoke.py cpu` (before queueing): the four T1-T4 target sets from polar batches equal the heavy-topology ones
  (1,000 train rows); every overlay H matches a sidecar H on the same parent by position; CE equals the polar front's
  CE; gradients on all heads; strict export load; config equals the stored polar M1's.
- `smoke.py gpu` (first job): compiled front with pause and resume, export, compiled C1 probe from that front.
- `score.py --step check`: the comparator's recorded M1 / M2 weights are the stored files pinned in `c1_local.py`.
