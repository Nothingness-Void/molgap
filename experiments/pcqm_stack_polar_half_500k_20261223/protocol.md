# Polar-H nodes on top of the compiled half front and compiled C1 (500K; frozen 2026-12-23, before any result)

## Question and why polar H is reopened

Does the polar-H gain (explicit N-H / O-H / S-H nodes) survive on top of the verified speed-ups (half-size front,
compiled forward), in a chain whose total training time is not longer than the current one?

`pcqm_polar_h_replicate_500k_20261216` stays **NOT REPLICATED** under its own rule (all 8 point estimates negative,
mean dev -1.28 / sel -1.85 meV, below its 3 meV scale-up bar). Reopen reasons: (1) the user changed the adoption rule
to "total training time not longer and error lower, no minimum size"; (2) the combination with the half front and the
compiled forward was never run.

## Lanes (one dual-T4 kernel, `nothingnessvoid`, two stages each)

| Lane | Seed | Stage `front` | Stage `c1` |
|---|---:|---|---|
| stack-s43 | 43 | `front_half.py` with polar H: arm `half`, 35 passes, compiled FP32, batch 256, train rows [0, 500000) | `half_c1.py` under `fast_run.py --compile`: 20 passes, seed 42, batch 256, stored polar-H M2 of seed 43 |
| stack-s44 | 44 | same, seed 44 | same, stored polar-H M2 of seed 44 |

- M2 is **not** retrained. The files are the final EMA M2 of the replicate's polar lanes (file sha256 `c819cdbf...` and
  `ae258a71...`, pinned in `stack_chain.py`; their weight hashes equal the `m2_init_sha256` of the replicate's C1).
- Hydrogen overlay `polar_h_550k.pt` (`85accf49...`): 653,965 nodes on train rows, 77,326 on dev rows. `stack_chain.py`
  asserts both counts before the first pass; training refuses to start otherwise. C1 predicts from 2D input only.
- C1 configuration is that of the replicate's polar lane (seed 42, batch 256, 20 passes), except compiled.
- The front seed sets backbone init, batch order and dropout (`front_half.py`). The replicate's M1 varied only the init
  and kept batch-order seed 42.

## Rule (`score.py`; dev rows [501000, 550000), K=1, final EMA)

- **Primary:** mean over the two seeds of per-molecule |error|, stack minus `heavy` of the replicate with the same seed.
  **ADOPT** if the point estimate is < 0 **and** the mean total chain time of the stack is not longer than the current
  chain's; else **DO_NOT_ADOPT**. No minimum size. The `block_bootstrap_widest` 95 % interval is reported; if it
  reaches 0 the gain is written as not proven.
- **Current chain** (the one behind the stored C1, 92.005 meV): M2 50 + M1 60 + C1 20 passes. Time = sum of
  `pass_seconds`: heavy M2 and heavy C1 of the same seed, M1 at 327.44 s x 60. Stack time = stored polar M2 of the same
  seed (5.2-5.3 h, slower than heavy M2) + this run's front and C1.
- Reported beside it, no decision: stack minus `polar` of the replicate (does the speed-up eat the gain), minus the
  stored C1, minus the stored heavy half-front lanes; time against the half-front chain (M2 + half front 60 + eager C1)
  and the 35-pass heavy and polar chains; median pass seconds; sel rows [600000, 650000) by local pure-2D inference.
- **Disagreements** are listed as flags (`NOT_BELOW_STORED_92`, `SLOWER_THAN_HALF_FRONT_CHAIN`,
  `BEHIND_POLAR_FULL_FRONT`, `SEL_NOT_BELOW_HEAVY`, `SEL_MISSING`). A flagged ADOPT is not applied automatically: the
  user decides with the flags in front of him.
- A lane without 35 front passes and 20 C1 passes is INCOMPLETE: resume, do not judge. A non-finite loss stops it:
  INCONCLUSIVE. Fixed endpoints only; no early stop, no snapshot choice from curves.

## Limits, stated before the run

- The half front was validated at 60 passes only; 35 passes with half size is a first-time combination.
- Stack minus `heavy` mixes three changes (hydrogens, half size at 35 passes, compile). The delta is not the effect of
  the hydrogens alone; the heavy half front already scored -0.71 meV against the stored C1.
- Front distance errors with H nodes (more, shorter pairs) are not comparable with heavy-atom fronts.
- One run per seed; the intervals cover dev-row sampling only. Comparators ran in other kernels and accounts.
- M2 time is taken from the stored run, not measured here. Pass times include two lanes sharing one host.
- Compiled dropout draws differ from eager. M2 stays eager and was not re-timed.

## Roles

Train rows [0, 500000); dev rows [500000, 550000), scored from 501000; sel rows [600000, 650000) for the report-only
inference. No row >= 3,250,000, official valid or test is read.

## Cost and resume

Estimated (not measured) about 4 h wall: front 35 x ~160 s, C1 20 x ~375 s, plus data builds; wall cap 6 h. A paused
lane resumes by adding `"kernel": "nothingnessvoid/molgap-stack-polar-half-500k"` to `resume` in both `arm.json`,
committing and pushing again.

## Checks before the push (run 2026-12-23)

- CPU: front initial backbone weights differ between seeds 42, 43, 44; scorer dry run on the stored polar chains.
- Local RTX 5060, `smoke_stack.py` with the triton interpreter: compiled front with H on 2048 / 512 rows, uninterrupted
  and paused + resumed (identical passes, 2 compiled graphs); C1 with H behind that half front, uninterrupted, paused +
  resumed and finalized; eager inference of the same weights against its dev predictions (max 3.1e-4 eV).
- **Not checked locally:** inductor code generation of C1. This machine has no C++ compiler, so the C1 smoke traces the
  graph with `aot_eager` through `fast_run.py`. Inductor compilation of the C1 back end passed on Kaggle T4 in
  `pcqm_fast_backbone_500k_20261223` (full front, no H).
- `score.py --step check` re-predicts the stored polar seed-43 sel file (max 3.4e-4 eV, MAE equal).
