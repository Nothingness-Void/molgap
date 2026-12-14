# Protocol: does a 4x wider C1 back beat the 5.89M C1 back at 500K?

Status: PREPARED (local RTX 5060, nothing trained yet). Plan owner: `experiments/pcqm_new_arch_design_20261212/PLAN_local_500k_program_20261214.md`, item 1.
No tail row (3,250,000 and above), official valid or test row is read at any step. Inference is pure 2D (no ETKDG, no 3D build). Seed 42.

## Question, hypothesis, mechanism

- Question: on 500,000 training rows, with the frozen 500K M1 front, does a 23.9M C1 back beat the 5.89M C1 back under the same recipe?
- Hypothesis: yes. big - control <= -2.0 meV, paired on dev, with a row-block bootstrap 95% CI whose upper end is below 0.
- Mechanism: C1 trains only 20 passes over a rich frozen front. If the back underfits, width helps. Width nulls exist for GPT-T and DeMol, not for C1. The train-dev gap in the logs (train gap L1 vs dev MAE) checks the premise.
- Changed mechanism: back width only (node 256 -> 544, heads 8 -> 17, pair 32, 12 layers). Control 5,886,945 params, big 23,898,861 params (asserted at build).

## Recipe (identical for both arms)

Read from the owner file `experiments/pcqm_tgt_stage3_exrbf_500k_20261206/train_config.json` (never copied): batch 256, 20 passes, fp32, lr 2.75e-4, min lr 1e-6, no warmup, cosine, wd 0.05, clip 1.0, EMA 0.999, loss = gap L1 + 0.5 denoise CE (KL term is 0 with a frozen M1).
Front: the frozen 500K M1 `retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt` (sha256 cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f, checked by `runtime.accepted_model`), in train mode (dropout on) during training, eval mode when scoring.
Differences from the exrbf C1 run (recorded, not hidden): both backs start from scratch (exrbf C1 started from the Stage 2 denoiser), so the 91.676 meV figure is not the reference; the reference is the local control. Hardware is the local 5060, not Kaggle T4.
Training rows: [0, 500000) from the fixed 500K shards. Label normalization: mean and std of those 500,000 labels.

## Gate (paired dev, rows [501000, 550000), 49,000 rows)

The guard `assert_disjoint_split` (gap 1000, never loosened) rejects dev rows within 1000 rows of a training row, so the scored dev range starts at 501,000 instead of 500,000. Both arms are scored on exactly these rows, once, with the final EMA, K=1, fp32.
Statistic: `block_bootstrap_widest(delta, rows)` from `src/molgap/router.py` (widest of block sizes 1000, 2000, 5000), delta = big - control.

- PASS: delta <= -2.0 meV and CI upper < 0.
- BELOW_GATE: -2.0 < delta < 0 and CI upper < 0. Then run seed 43 for both arms; PASS needs the two-seed mean <= -1.0 and both seeds negative.
- NULL: anything else. It closes C1 width at 500K for this recipe.
- Why -2.0: row bootstrap does not measure training noise; the only 500K init range we have (GPT-T, 5 inits) is 1.33 meV, SD 0.52. A non-finite loss or gradient stops the run (the engine raises); that is INCONCLUSIVE, not a width result.

## Chain and limits

`train_chain.py`: big arm, then control arm, then `score_c1_capacity.py`. Each arm checkpoints every pass and resumes (rerun the same command). Launch only under `platforms/local/gpu_lock.py run`. workers = 0, no DeMol, per-process memory fraction 0.9.
Watchdog: abort when host RAM > 85% or the whole card is above 7.6 GB (`TGT_VRAM_LIMIT_GB`). The desktop (browser, chat apps) holds about 3.8 GB of the 8 GB card; that counts against the limit and is not ours to stop.
Batch rule: batch 256 in one step. If big does not fit, both arms use 2 x 128 gradient accumulation (the back has no batch-statistic layer: `assert_no_batchnorm`; the micro-batch terms are weighted by molecule counts so the loss equals the batch-256 loss). The choice is recorded in STATUS.md.
Per-pass dev MAE in the log is for monitoring only; no checkpoint is chosen by it.

## Next

PASS: seed 43 pair, then test big as an ensemble member, then ask the user about full scale. BELOW_GATE: seed 43. NULL: record, close, take the next job in the plan.

## Addendum 2026-12-14 21:30 JST: train-vs-dev reading rules (written before either arm finished and before any gate score)

Scorer: `score_train_slice.py` (CPU only; reads the final EMA of each arm, `train_log.jsonl` and the gate file `result.json`; writes `train_slice.json` and `reading.json`). Rules (pre-registered; copied verbatim from the planner):

- Gate verdict unchanged (PASS / BELOW_GATE / NULL as above).
- Fit statistics: train_pct (live train metric, last 5 passes, repo rule archive.py:11-13 threshold 2%) and train_eval_pct (eval-mode EMA MAE on train rows [0,49000)). Also report each arm's generalisation gap = dev MAE - train-slice MAE.
- Class "memorisation": verdict NULL with delta >= 0, and train_pct < -2 and train_eval_pct < -2.
- Class "underfit_or_optimisation": verdict NULL and train_pct >= -2 and train_eval_pct >= -2.
- Class "within_noise": verdict NULL with delta < 0 (CI crosses 0); fit statistics reported, no trigger.
- Anything else: "insufficient_evidence".
- Triggers: PASS or BELOW_GATE -> protocol Next (seed 43 pair). memorisation -> one big-arm run with back DropPath 0.1 becomes eligible, after a closed-list check and design review; gate vs big s42 by the seed rule. underfit_or_optimisation -> close width; plan rank 5 (40 passes on control) becomes eligible. within_noise or insufficient_evidence -> close width at this recipe; no follow-up from this experiment.
- No checkpoint is picked from these numbers; train rows only, no dev or tail rows used for fitting anything.

Definitions the scorer implements (added at the same time, before any result): train_pct = 100 x (tail_big - tail_control) / tail_control, where tail = mean of the last 5 passes of `train_gap_l1` x label std in meV (the `analyze.py` definition); train_eval_pct is the same formula on the two train-slice MAEs; delta = big - control from `result.json`. Rules apply in the listed order, first match wins: a NULL with delta < 0 and both fit statistics >= -2 is therefore "underfit_or_optimisation", and "within_noise" covers a NULL with delta < 0 where at least one fit statistic is below -2. For PASS or BELOW_GATE the Triggers line governs and `reading.json` records class `gate_PASS` or `gate_BELOW_GATE`.
