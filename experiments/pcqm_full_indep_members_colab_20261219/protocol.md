# Protocol: do two independent full-scale C1 members beat the single full-scale C1? (frozen 2026-12-19, before any training)

Status: FROZEN before any member training and before any member tail read. Nothing is trained or queued by this file.
Authority: the user approved Colab spend for two members on 2026-12-19 (budget cap 230 CU). This is a new, prospective rule.
The registered full-scale C1 tail reading (`pcqm_tgt_325m_s2s3_colab_20261207`, INCONCLUSIVE) was taken with no frozen rule.
It is used here only as a reference number and as one ensemble member. This rule does not change that record.

## Question

At 3.25M rows, does a three-model equal-weight ensemble of the registered C1 and two C1 members with independently
initialised M2 backbones beat the registered C1 alone by at least 1.5 meV on the tail holdout?

## Design (what a member is)

Member k in {1, 2}, with `backbone_init_seed` 43 and 44.

- Front: the same frozen full M1 (`final_ema.pt`, sha256 `e8fbc0b7f22d5aa1be2e288ca099b71062e015bedbd4617200fa678bd5bdfb70`). M1 is not retrained.
- Stage 2: a new M2 (M2'), the registered recipe unchanged (50 passes, noisy DFT distances, sigma 0.15, batch 1024, TF32,
  3,250,000 rows of the minus-tail store). The only change is the backbone init seed: 42 becomes 43 or 44.
- Stage 3: C1 (Expected-RBF back) from M2' final EMA, the registered recipe unchanged (20 passes, lr 5.5e-4, batch 1024, EMA 0.996).
- M3 is not trained. Nothing else differs.
- Why this and not another split: `make_bond_local_model` builds the backbone under a hard-coded `manual_seed(42)`, so a trainer
  seed never changes it. The registered C1 and every C1 seed start from one M2, so a second seed gives a same-M2 member.
  The 500K precedent (`pcqm_c1_indep_m2_500k_20261216`, PASS: pair -1.51 meV, residual correlation 0.952 against 0.98) changed
  only the backbone init seed. This run does the same. The stage structure (M2 then C1 on a frozen M1) leaves no better split:
  C1 needs the finished M2' EMA, and M1 is shared.
- Shared with the registered run on purpose: trainer seed 42, head and DistanceInput init, batch order and noise draws.
  So the members differ from the registered C1 in the backbone init only. This is a design choice, not a claim that the init
  seed is the cause of any gain (the 500K run could not separate init seed, a second pretraining and the platform).
- The trainer code is reused byte for byte from `experiments/pcqm_tgt_325m_s2s3_colab_20261207/` (hashes in `verify_local.py`).
  `train_member.py` only injects `backbone_init_seed` into the config (so it lands in the run identity) and replaces the
  backbone builder with the same builder under another init seed. At seed 42 it is bit-identical to the registered builder
  (checked by `verify_local.py`).

## Hardware does not change the rule

The rule below depends on checkpoints only. A100 or L4 changes speed, not the recipe: same precision (TF32 on, bf16 off),
same batch, passes, learning rate, EMA, seeds and code. The run identity holds no hardware field, so a checkpoint made on one card
resumes on the other. The registered run already mixed L4 (stage 2) and A100 (stage 3). Results from the two cards are
statistically equivalent, not bit-identical (cuDNN benchmark and atomics are not deterministic). T4 is not allowed: it has no
TF32, so it would train in full FP32 and the numerics would differ. `train_member.py --gpu A100|L4` stops with exit 3 on any other card.

## Frozen scoring (set before any member trains)

1. Each member's final C1 `final_ema.pt` is scored on the tail holdout (rows [3,250,000, 3,378,605)) exactly once, offline, on the local
   RTX 5060, with the registered scorer and the registered arguments:
   `experiments/pcqm_tgt_325m_s2s3_colab_20261207/eval_tail_holdout_tgt.py --arm stage3_c1 --m1 <M1> --checkpoint <member final_ema.pt> --data-root D:/molgap-data/pcqm_full_train_v1 --k-list 1,8 --batch-size 256 --seed 0 --out <report> --save-predictions <dir>`
   (FP32, deterministic algorithms, pure 2D, K=8 expected-RBF with M1 dropout). The primary reading is K=8; K=1 is report only.
   No checkpoint other than the two final EMA files is read on the tail. No M2' checkpoint, no `last_checkpoint.pt`, no pass snapshot.
   No checkpoint selection, no weight tuning, no re-run after seeing a number. A scorer crash before any number exists may be re-run.
2. The registered C1 K=8 predictions are not recomputed. The file `D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/tail_eval/preds/stage3_c1_tail_holdout_v1_k8.pt`
   (sha256 `9e2126bd482305bb2ec799a33457b1b6a636b3d65feaefb05d592d795279170c`, MAE 81.2486 meV) is the third ensemble member.
3. `score_ensemble.py` reads only the three saved prediction files. It checks that `source_idx` and truth are identical across them,
   takes the equal-weight mean of the K=8 predictions (weights 1/3, 1/3, 1/3, fixed now), and computes the OGB MAE in meV (float64, no rounding).
   It reports the members-only ensemble (two members, equal weight) and the three single MAEs. It also reports, for information only,
   a paired bootstrap of ensemble minus registered C1 (2000 draws, seed 0). The rule does not use the bootstrap.
4. Not used for the verdict: the 83.78 meV leaderboard row, K=1 numbers, the members-only ensemble, any official valid or test number.

## Verdict map (all comparisons at full float precision in meV; bounds below are inclusive as written)

Let R = 81.249 (registered C1 K=8), e3 = three-model ensemble MAE, m1 and m2 = member K=8 MAEs.

| Verdict | Condition |
|---|---|
| INCOMPLETE | a member did not reach a COMPLETE C1 manifest, or its tail scoring did not produce a number |
| INVALID (sanity band) | both complete and any `abs(m_k - R) > 2.0` (outside [79.249, 83.249]); the recipe did not reproduce, so e3 is not read. A member far better than R is escalated to the user, not adopted |
| ADOPT | valid and `e3 <= 79.75` (at least 1.5 meV below R) |
| LIMITED | valid and `79.75 < e3 <= 80.75` |
| NULL | valid and `e3 > 80.75` |

What each outcome changes: ADOPT makes independently pretrained members the route for full-scale ensembles (the user decides the next step and cost).
LIMITED reports the gain as real but below the bar and adds no spend. NULL closes the line: independent pretraining is not worth its cost at full scale.
INVALID and INCOMPLETE are not negatives. A rerun needs a new registration. No retry after reading e3.

## Roles

Training rows are [0, 3,250,000) of the minus-tail store (sha256 `d091751905a60b30eb34805c9971f992fcd003dc8482e1957958f9c2dc759219`). The tail is never trained on, tuned on,
uploaded or read during design, and is read once per final checkpoint as above. The in-run sanity check scores 10,000 training rows only.
Official validation and test are not used. Pure 2D at inference.

## Budget, time and hardware plan

Sources: stage 2 on L4, mean pass 985.5 s over 50 passes (measured, 13.69 h); C1 on A100 mean 532.2 s over 20 passes (measured, 2.96 h);
M3 on A100 mean 521.7 s (measured); M3 on L4 1326 s over 2 passes (supervisor log, measured, 2 passes only). Stage 2 on A100 is not measured:
estimate 985.5 / (1326 / 521.7 = 2.55) = 386 s per pass, 5.36 h, with an upper bound of 521.7 s per pass, 7.25 h (stage 2 does no M1 forward, so it is not slower than stage 3).
C1 on L4 is estimated as 1326 s per pass, 7.37 h. Session overhead (create, pip, upload of about 625 MB, unzip, hash, load, final sanity) is estimated at 0.5 h per session; it is not measured.
Rates: A100 6.77 CU/h (high-memory; standard 5.3), L4 1.54 CU/h (plugin catalog dated 2026-12-03). Peak GPU memory in the registered run was 11.0 GB, so L4 (22.5 GB) and A100 40 GB both fit.

Per member (estimated unless marked measured):

| Route | Stage 2 | C1 | Sessions | Wall h | CU |
|---|---|---|---|---|---|
| A100 all | 5.36 h (upper 7.25) | 2.96 h (measured) | 1 | 8.8 (upper 10.7) | 59.7 at 6.77 (upper 72.5); 46.7 at 5.3 |
| L4 all | 13.69 h (measured) | 7.37 h | 3 (stage 2 as 25 + 25 passes, then C1) | 22.6 | 34.7 |
| Mixed (registered run's split: stage 2 on L4, C1 on A100) | 13.69 h | 2.96 h | 3 | 18.2 | 46.0 |

Both members: A100 all 119 CU (upper 145); L4 all 69 CU; mixed 92 CU.
Worst case that is still planned: both members on A100 at the upper bound, each losing at most one 10-pass chunk and paying one extra session
(10.7 + 1.45 + 0.5 = 12.7 h, 85.7 CU each): 171 CU, under the 230 cap. If checkpoints cannot be kept off the VM disk, a lost VM costs a full stage 2 redo
(18.5 h, 125 CU per member, 250 CU for two, over the cap). Cut then: run member 2's stage 2 on L4 (worst about 70 CU), total about 195 CU.
Hard stops: cumulative CU burned by this experiment above 100 per member or 230 in total ends the run and is reported; no new session starts above those marks.

Segments and resume: the trainer saves `last_checkpoint.pt` after every pass and resumes from it (identity-checked). No session limit is assumed;
the only observed drop is the registered stage 2 session that ended after 3.1 h. Plan: A100, one session for stage 2 and C1 with a pull of
`last_checkpoint.pt` after passes 10, 20, 30, 40, 50 of stage 2 and after C1 pass 10; L4, stage 2 as two segments (`--stop-after-pass 25`, then 50), then C1 as a third.
A GPU type may change only at a stage or segment boundary (the checkpoint is valid on both cards).
When a GPU type is unavailable: retry A100 at +0, +5 and +15 minutes; then fall back to L4 for the same stage (12-06 shows A100 "Service Unavailable" twice before L4 worked);
never T4; re-try A100 at the next boundary. Every runtime is stopped at the end of every session and the burn rate is checked to be 0.00/hr.

Order if both members run: in parallel on the two accounts (member 1 on account A, member 2 on account B; either account can pay any stage:
worst single member 125 CU against 199.99 on B) is fastest; sequential on one account costs the same CU and doubles the wall time.
Times for a start at 2026-12-19 23:30 JST (assumption): A100 parallel done 12-20 08:19 (upper 10:12), A100 sequential 17:08 (upper 20:55),
mixed parallel 17:39, mixed sequential 12-21 11:48, L4 parallel 22:03, L4 sequential 12-21 20:37. Add about 0.5 h per member for the local tail scoring (estimated from 2.8 ms per molecule at K=8).

## Outstanding conditions before a real submit

The registered Colab adapter cannot yet carry this run (see the report that accompanies this protocol): it uploads only git-tracked files, so the store, M1 and
any resume checkpoint cannot reach the VM; it runs the entry as one blocking call and downloads only at the end; job, session and receipt are keyed by the
experiment directory, so two members cannot run in parallel; there is no `--gpu` or `--account` override. None of this changes the rule above.

## Amendment 1 (2026-12-19, before any training and before any member tail read; no rule changes)

- Found while building the code: at the current HEAD the registered trainer and scorer cannot build a model. `models.bare_backbone()` calls
  `construct_family_model(None, None)`, which since U6 (3d2333038) reads `recipe.seed` and fails on None. `tgt_compat.py` replaces the builder
  with `construct_family_model(SimpleNamespace(seed=N), None)`. `verify_local.py` shows that N = 42 gives the same weights as the pre-U6 builder.
  The scorer is therefore run as `eval_member_tail.py`, which applies `tgt_compat.install(42)` and calls the registered
  `eval_tail_holdout_tgt.main` with the arguments in scoring item 1, unchanged. Weights load with `strict=True`, so the builder cannot change a prediction.
- Budget figures in this file use a 2.55 L4/A100 ratio (rounded); with the measured 2.54 the A100 stage 2 estimate is 5.38 h and the A100-all member estimate 59.9 CU. Conclusions are the same.
- Inputs, caps and commands for the Colab driver are in `colab_job.json`.
