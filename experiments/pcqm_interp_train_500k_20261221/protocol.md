# Protocol: train the C1 back on interpolated distances (500K, local, two seeds, pre-registered)

Frozen 2026-12-21 before any training pass of this experiment. Local RTX 5060 only, one GPU job at a time, `num_workers` 0. Tail
holdout (rows >= 3,250,000), official valid and test are never read. Inference stays pure 2D: true DFT distances enter only as a
training signal (allowed since the DFT-as-training-signal ruling; coordinates are never an inference input).

## Question
`pcqm_interp_dist_diag_20261220` fed the frozen C1 a mix `(1-q)*x_pred + q*x_true` and found a response at q = 0.25 that is 0.42 of
the full oracle gain (D25/D1, PROCEED_TO_TRAINING_ARMS). That was inference only on an off-distribution input. Does a C1 *trained*
on such mixes score lower on pure-2D dev than the matched control? A null means the back already gets the robustness benefit from the
noisy M2 pretraining and the single-model 500K line is on a plateau.

## Arm `interp`
C1 back (`C1_exrbf_frozen` of `pcqm_tgt_stage3_exrbf_500k_20261206`), frozen front M1, initialised from the same M2 as its control,
fine-tuned 20 passes on training rows [0, 500000) exactly like the control (batch 256 size-sorted, AdamW lr 2.75e-4 / wd 0.05 / clip 1,
EMA 0.999, cosine to 1e-6 without warmup, lambda_denoise 0.5, fp32, batch-order and dropout seed 42). **One change.** Per training
molecule and step draw q: q = 0 with probability 0.8, q = 1 with probability 0.1, q ~ U[0.4, 0.6] with probability 0.1 (Uni-Mol+
recipe). C1 reads x = (1-q)*x_pred + q*x_true, the 66-number row per atom pair that `ExpectedRBFDistanceInput` builds
(expected RBF, entropy, std); x_true = [RBF(true DFT distance, clamped to 8.5 A), entropy 0, std 0], the same object as in
`qsweep.py` and the oracle experiment. Molecules without DFT coordinates keep q = 0. The draw is a function of the step number, so a
paused and resumed run draws the same q as an uninterrupted one. Dev scoring, the per-pass dev monitor and the final predictions run
with q = 0 and pure-2D batches (no coordinates). The denoise loss is unchanged: on q > 0 samples its target is partly readable from the
input; that is part of the recipe being tested, not a second change. Code: `interp_train.py`, a hook around the existing wrapper
`pcqm_c1_passes40_500k_20261216/back_passes.py` (no shared file edited). Its `train_log.jsonl` logs `train_q_mean`, `train_q_one_frac`,
`train_q_mid_frac` per pass (expected 0.15, 0.10, 0.10).

## Matched controls (reused; stored per-row dev predictions, final EMA, K=1)
| | seed 42 | seed 43 |
|---|---|---|
| Control run | `front-short35-20261215/c1` (local RTX 5060) | `polar-h-replicate-20261216` heavy lane, stage C (Kaggle T4) |
| Front M1 | `front-short35-20261215/M1_molmean/final_ema.pt` (35 passes, init 42) | `.../heavy/B/M1_molmean/final_ema.pt` (35 passes, init 43) |
| Back init M2 | accepted `M2_sigma015` (init 42) | `.../heavy/A/M2_sigma015/final_ema.pt` (init 43, pretrained on the same T4 lane) |
| Back passes, batch-order seed | 20, 42 | 20, 42 (`train_config.json` of `exrbf_train.py`) |
| Control dev MAE, 49,000 rows (gate) | 91.490 | 91.547 |
| Recorded identity: M1 / M2 weight hash | `c5b2b06d...` / `460698c2...` | `b3718e6e...` / `5b742a93...` |

The arm is built from the identical M1 and M2 files; `smoke` and the arm's `gate3_cloud.json` must show the same two weight hashes
and the same `source` hashes (`exrbf_train.py`, `infer_diag.py`, `runtime.py`, `train_config.json`) as the control record, otherwise the
control is not reused and is rerun with the arm's config (stated in `decision.md`). Backbone init seed: the C1 and M1 modules are
built with a seeded backbone only for their shapes and then overwritten by strict `load_state_dict` of both checkpoints, so the
hard-coded init seed 42 of the family constructor does not enter the arm. The two seeds therefore differ in **M1 and M2** (independent
init-42 and init-43 pretraining chains), not in batch order, dropout or q stream. They are two chains, not a noise estimate of one.
Known mixing: the s43 control ran on a T4 (torch 2.11), the s43 arm runs on the 5060; platform and GPU-kernel nondeterminism sit in that
delta (the polar-H record bounded the T4-versus-5060 gap of heavy 35-pass chains at about 0.4 meV; the init spread of one chain is sd 0.19 meV).

## Rows
Train [0, 500000). Gate rows dev [501000, 550000), 49,000 rows (1000 rows clear of training; `molgap.router.assert_disjoint_split` runs in
`score_interp.py`). Used many times; the only scored set. The per-pass dev monitor (all 50,000 dev rows, q = 0) is logged, never used for
a snapshot, stop or choice: the final-pass EMA is the only model scored.

## Frozen rule (`score_interp.py` implements exactly this)
Metric: C1 dev **K=1** (the control number 91.490 / 91.547 is K=1) final-EMA Gap MAE in meV. delta(seed) = arm MAE - matched-control MAE on
the same rows; row-level paired bootstrap, 10,000 resamples, seed 0 (the same resamples for every contrast). Two-seed mean delta = mean of
the two seeds' per-row deltas.
- **PASS**: delta(42) <= -3.0 AND delta(43) <= -3.0 AND the 95% CI upper bound of the two-seed mean delta < -1.5.
- **POSITIVE_BELOW_GATE**: not PASS, and both seed deltas <= -1.0 (the ruling names (-3.0, -1.0]; this also covers the unnamed edge cases
  such as both <= -3.0 with a mean CI upper bound >= -1.5).
- **NULL** otherwise (RML: `NEGATIVE_UNDER_CONTRACT`, failure mode `below_gate`, as earlier closures did; no early-stop policy beyond the next rule).
- **Early stop**: after s42 is scored, if delta(42) > -1.0 meV, s43 is not run; close as NULL with s43 not run, INSUFFICIENT for PASS.
Report only, never decide: K=8 MAE of both arms and controls; per-band delta where the band is the molecule's longest shortest path
(diameter in hops: <=3, 4-6, 7-9, >=10), the molecule-level proxy for where long-range pairs exist (a gap error is per molecule, a hop
band is per pair; the per-pair band effect on the frozen C1 is in the diagnostic's `per_hop_band`); n per band.

## Cost, limits and safety
Control C1 wall on this machine: 1.38 h (20 passes). Estimate per seed about 1.5 h; stop and report instead of submitting if the smoke
extrapolates beyond 4.5 h. One job at a time through `platforms/local/local_sched.py`; watchdog: stop when host RAM free < 3 GB (the
scheduler requeues; the run resumes from its pass checkpoint) or the whole card passes 7.2 GB (`TGT_VRAM_LIMIT_GB`). Tail rows, official
valid and test are not read.

## Commands (worktree root; artifacts outside git in `D:/molgap-artifacts/interp-train-20261221/`)
```
python experiments/pcqm_interp_train_500k_20261221/interp_train.py --m1 <M1> --m2 <M2> --out D:/molgap-artifacts/interp-train-20261221/s42 --init-seed 42
python experiments/pcqm_interp_train_500k_20261221/score_interp.py --seeds 42        # then, only if allowed: --seeds 42 43
```
The same command resumes a paused or preempted run (the engine reloads `last_checkpoint.pt`).
