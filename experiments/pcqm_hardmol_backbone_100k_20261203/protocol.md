# Primitive-keyed atom attention at 100K (preregistration, design stage)

Written before any training. Pure 2D inference. Target: gap (eV), PubChemQC B3LYP. Nothing had run when this was
written. The code (`models.py`, `run.py`, `build.py`, `analyze.py`) is now written and was rehearsed locally (README,
section 7). [README.md](README.md) owns the evidence review, the mechanism and the next steps; this file owns the rules.

## Question and decision

Observed deficiency (descriptive, post hoc, non-protected rows 500,000-569,999, 70,000 rows; re-derived in
[evidence/hard_points_repro.json](evidence/hard_points_repro.json)): the P1 500K pure-2D model errs most on
molecules without an aromatic ring (matched +60 meV), acyclic molecules (+28), rings of 7+ atoms (+35), stereo C=C
(+21), C=N/N=N (+11) and secondary amines (+11). A 3D oracle does not cure them. Carboxylic acids (+56) and
tertiary amines (+21) are mostly cured by 3D, so they are conformation-limited, not representation-limited.

**Question.** Does letting atoms attend to bond tokens and radius-1 group tokens (keys and values carry bond and
group identity) beat the same backbone that attends to atom tokens, and does the gain sit on the hard classes?

Decision it changes: `ADVANCE` allows one paired 500K proposal (needs separate user authority). The RML outcome for
`ADVANCE` is not preset. It is chosen at closure from the decision file: `POSITIVE_UNDER_CONTRACT` only if the strict
contract and every pre-registered gate hold, otherwise `POSITIVE_BELOW_GATE`; never `READY_FOR_DESKTOP`, which needs a
separate promotion. **Preregistered
principle: a 100K negative is recorded as "limited at 100K", never as "architecture rejected".** At 100K, learning-rate
annealing to zero and data limits cannot be told apart from a bad mechanism by an endpoint number: PPGN's and SSWL's
100K endpoints looked weak and the 500K pair gave a different picture (PPGN's 100K effect of -15.6 meV was gone at
500K, `T-pcqm-ppgn-500k-20261203-s42`, E = +0.152; SSWL kept -3.3). So no absolute 100K number stops the route. The
curves decide: whether the gain fades over passes 20/40/60, whether the held-LR branch keeps falling, and the
train/dev gap. Scaling up always needs new evidence beyond this screen.

## Arms (one T4 each, one Kaggle T4x2 session, run at the same time)

| Arm | Model | What it tests |
|---|---|---|
| 1 `primitive` | `HardMolBackbone("primitive")`, 5,039,169 parameters | Keys and values from bond tokens (heads 0-3) and radius-1 group tokens (heads 4-7) |
| 2 `atom` | `HardMolBackbone("atom")`, 5,045,505 parameters (+0.13 %) | Same heads, softmaxes, distance bias, query/output maps; keys and values from atom states; bond type reachable as a bias on bonded atom pairs; FFN widened 512 to 1088 to match parameters |

Each arm carries an LR-hold branch (`primitive_hold`, `atom_hold`): it restarts from that arm's pass-40 snapshot
(EMA, weights, optimizer) and keeps the pass-40 LR (0.28 of peak) for passes 41-60 instead of annealing to zero. A
branch inside an arm is not an arm; there are exactly two arms and no others. Chains: GPU 0 `primitive` then
`primitive_hold`, GPU 1 `atom` then `atom_hold`. Arm 2 is a mechanism control, not a GPT-T stand-in. Nothing is
retrained for reference.

**Known confound.** Arm 2's extra capacity sits in its feed-forward layer (512 to 1088). If arm 1 minus arm 2 is
`gone`, that may only mean "bond/group keys are equivalent to a feed-forward twice as wide", not that they do
nothing. This is why a `gone` result is `confounded_change` and not a rejection. No further arm is added.

## Data and roles

Train rows 0-99,999 from the fixed 100K mount (`pcqm4mv2-ogb-fixed-100k-v1`, manifest SHA-256
`1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d`); development rows 500,000-549,999 from the fixed
500K mount (`pcqm4mv2-ogb-fixed-500k-scnet-v1`, `630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`).
This is the cohort of `archive:experiments/pcqm_ppgn_fullcap_100k_20261202/protocol.md`. Shard hashes and exact source
indices are checked. Seed 42, one run per arm, ordered dev predictions saved every pass.

Protected roles: `tail_holdout_v1`, official valid and test are never read, tuned on, selected on or uploaded, and
no analysis here uses any session's tail slice. If a final checkpoint is ever scored on the tail set, that is one
offline call to `platforms/local/pcqm_tail_holdout_eval.py` after the decision, and it changes nothing.

**Hypothesis exposure (stated, not hidden).** The hard-class evidence above was computed on rows 500,000-569,999,
which include this screen's development rows, from P1 per-row errors (aggregate tables only; no model here has seen
those labels). The design was shaped by it. So the slice rule (R4) is a consistency check, not independent
validation, and rules 1-3 use no slice. Rows 550,000-569,999 are not in any Kaggle mount.

## Recipe (identical for both arms; not tuned)

Batch size up to 128 (784 updates per full pass with the existing size buckets), FP32, no TF32, AdamW (fused)
weight decay 0.05, peak LR 0.001, 4 warmup passes then
cosine to zero over 60 passes, EMA 0.999 per update, DropPath 0.10 on both residual branches, L1 loss on the gap
centered by the train mean, 60 passes (47,040 updates, 6.0 M presentations). Batch order and DropPath use a
per-pass seed (42 + pass), identical across arms, so a resumed run equals an uninterrupted one. Atom embedding and
readout are built first, so they start from the same values in both arms. `check_model.py` checks that the embedding
and readout tensors are bit-identical. No early stop, no best-pass state. The only interruption is the
platform wall limit, after which the same run resumes from its checkpoint.

## Fixed readings (development rows, EMA, never a pick)

`M_a(k)` is the dev MAE of the EMA after pass k of arm a. Fixed readings: k = 20, 40, 60. Intervals: paired row
bootstrap, 2,000 resamples, seed 42, percentile 95 %. The bootstrap measures dev-row sampling only, not training
randomness.

**Threshold `T = 3 meV`.** Source: RML `pcqm-k1-init-noise-100k` (seed 43 and 44 inits differ from seed 42 by -1.63 and
-0.65 meV, `experiments/pcqm_k1_init_noise_100k/decision.md`) and `pcqm-gptrans-pairnorm-init-noise-500k` (five-init
range 1.332 meV, SD 0.520 meV, `experiments/pcqm_gptrans_pairnorm_init_noise_500k/decision.md`). Those are other models.
3 meV is 1.8 times the largest 100K init gap seen. This architecture's own init noise is unmeasured.

**References (strict reference for these exact rows: none, so pending).** Five numbers exist, all cited, none
retrained. Their rows and reading rules differ, so they are not mixed into one denominator. This screen reads the
fixed pass-60 EMA. A "best" value was picked by the source job at its best pass, so it is optimistic against a fixed
reading; the pass-60 value is listed where the source records it.

| Name | meV | What it is |
|---|---:|---|
| `v4_strict_rows100k_best` | 156.627 (best, epoch 59) | RML `TB-gptrans-t-100k-v4-reference`: GPT-T V4, P100, 60 epochs, 46,860 steps, seed 42, best epoch 59 (no pass-60 value recorded), dev rows 100,000-149,999 of the 100K mount (`experiments/pcqm_gptrans_t_100k_v4/decision.md`) |
| `pun_100k_job_final_rows100k` | 139.867 (pass 60) | Same-job `pair_update_norm` control, T4, EMA 0.999, seed 42, dev rows 100,000-149,999: the same reading as this screen (`experiments/pcqm_demol_cin_late_giveback_20261119/protocol.md`, lines 15-16 and 63) |
| `pun_100k_job_best_rows100k` | 139.440 (best, pass 42) | Same control, best-pass EMA (`.../pcqm_demol_cin_late_giveback_20261119/protocol.md`; `experiments/pcqm_geco_2d_100k_20261128/decision.md` and `.../pcqm_unified_graph_gt_100k_20261128/decision.md` state 139.440192) |
| `probe_a06f_rows500k` | 156.090 (best checkpoint) | 100K-trained GPT-T `best_model.pt` (SHA-256 `a06f1f163dc6...d0565`, reference arm of `experiments/pcqm_gptrans_centered_logits_100k_kaggle1_pair`), evaluated frozen on rows 500,000-549,999, post hoc (`archive:experiments/pcqm_ppgn_100k_20261201/evidence/residuals.json`, `"posthoc": true`) |
| `probe_e70c_rows500k` | 150.981 (best checkpoint) | Same probe file, `pair_update_norm` checkpoint (SHA-256 `e70c922d5ddd...dfd82fa`) |

Row effect is small. The same `e70c` checkpoint scores 151.784 on rows 100,000-149,999 and 150.981 on rows
500,000-549,999 (`experiments/pcqm_gptrans_pair_norm_100k/acceptance.json`; `experiments/pcqm_gptrans_frozen_transfer_probe/decision.md`),
a difference of about 0.8 meV. The gap between 139.44 and 151.78 comes from the job and recipe (different runs), not from rows.
The absolute ratio `r_x = M_1(60) / x` is **auxiliary and never gates**. It is reported against all five
denominators with the label `near` if every `r_x <= 1.10`, `far` if every `r_x > 1.10`, else `ambiguous`. It stays out
of the gate because no strict reference exists for this screen's rows and the denominators come from different jobs
and recipes. No threshold is tied to one denominator. The deciding test is arm 1 against arm 2 in the same kernel.

## Rules

1. **Mechanism effect** `E = M_1(60) - M_2(60)` with CI. `reversed`: CI wholly above 0. `gone`: CI contains 0.
   `small`: CI wholly below 0 and `|E| < T`. `real`: CI wholly below 0 and `|E| >= T`. `E_hold = M_1h(60) - M_2h(60)`
   (the held-LR branches) is labelled the same way.
2. **Auxiliary ratio** as above (reported, not gated).
3. **Curve shape** from fixed readings (passes 20, 40, 60). Gain path `G(k) = M_2(k) - M_1(k)`. `fades`:
   `G(20) - G(60) >= T`. `grows`: `G(60) - G(20) >= T`. `stable`: otherwise. For arm 1: `L = M_1(40) - M_1(60)`,
   `H = M_1(40) - M_1h(60)` (CI), `A = M_1h(60) - M_1(60)` (annealing benefit). `unfinished`: CI of H wholly above 0
   and `H >= T`. `annealing_driven`: `H < 1 meV`, `A >= 0.5 L` and `L >= T`. `mixed`: otherwise. The same L and H are
   reported for arm 2. The train/dev gap (`M_a(60)` minus the logged train MAE) is reported for both arms, not gated.
4. **Where the gain sits** (label-free slice membership frozen in `slice_membership.json`, SHA-256
   `112d7b016e90b8145ebfbb5f2077d4a48696ae59c6db056905009f2e9ba5c440`, rows 500,000-549,999, RDKit flags only, no gap).
   `E_h`: paired difference on `hard_union` (no aromatic ring, acyclic, ring >= 7, stereo C=C; 15,786 rows). `E_r`: on
   the other 34,214 rows. `D = E_h - E_r` with CI (same bootstrap seed). Labels, checked in this order, exclusive and
   exhaustive: `tradeoff` if `E_r >= +T`; else `not_targeted` if `E_h > -T`; else `targeted` if the CI of D is wholly
   below 0; else `general`. Also reported, not gated: E on imine/azo, secondary amine, 2+ aromatic rings, and on the
   conformation-limited classes (carboxylic acid, tertiary amine). All slices are descriptive and post hoc.

## Truth table (arm 1 vs arm 2)

| Rule 1 | Rule 3 gain path | Rule 1 on hold branches | Rule 4 | Rule 3 arm-1 hold label | Decision | failure_mode |
|---|---|---|---|---|---|---|
| `gone` or `reversed` | any | any | any | any | `LIMITED_AT_100K` | `confounded_change` |
| `small` | any | any | any | any | `INCONCLUSIVE` | `below_gate` |
| `real` | `fades` | any | any | any | `INCONCLUSIVE` | `early_gain_fades` |
| `real` | `stable`/`grows` | `small`, `gone`, `reversed` | any | any | `INCONCLUSIVE` | `discriminator_missing` |
| `real` | `stable`/`grows` | `real` | `not_targeted`, `tradeoff` | any | `INCONCLUSIVE` | `discriminator_missing` |
| `real` | `stable`/`grows` | `real` | `targeted`, `general` | `annealing_driven`, `mixed` | `INCONCLUSIVE` | `discriminator_missing` |
| `real` | `stable`/`grows` | `real` | `targeted`, `general` | `unfinished` | `ADVANCE` | none |

`LIMITED_AT_100K` closes the RML record as `NEGATIVE_UNDER_CONTRACT` with the reading "limited at this scale and
contrast, architecture not rejected"; if arm 1 is also `unfinished`, the attribution says `discriminator_missing` too
(failure_mode takes one value). `LIMITED_AT_100K` and `INCONCLUSIVE` release nothing: no seed, schedule, width or scale
repeat follows without new evidence and a person's authorization. `ADVANCE` only proposes one paired 500K run. The
auxiliary ratio, the train/dev gap and the slice results go into the attribution next to the decision. If arm 2 is
near the references while E is `gone`, that is recorded as an observation of arm 2, not a new run. `analyze.py`
implements this table. The experiment has one trajectory and one verdict (README).

## Cost (T4 extrapolation, uncertain)

Measured locally (RTX 5060, this code, full 100K train rows plus 50K dev rows, one pass, deterministic mode): arm 1
45.0 s, arm 2 31.8 s. The accepted PPGN matmul pass was 20.9 s locally at 50K train rows (template README) and 55.98 s
on a T4 at 100K rows; taking the T4 as about 1.7 times local gives about 76 s (arm 1) and 54 s (arm 2) per pass. Arm 1
chain: 80 passes (60 plus the 20-pass hold) about 1.7 h; arm 2 chain about 1.2 h. The session is the longer chain plus
data load: **planned wall 1.8 h, plausible 1.3-2.4 h**, billed as the whole 2xT4 session (about 3.6 allocated
T4-hours). The hold branches add about 0.5 h to a no-hold plan. The factor 1.7 comes from one other model, the local run
includes `use_deterministic_algorithms(True)`, and Kaggle2 (kaseichou) has about 13.4 h left (a recorded value, not measured now; it is read again with `check_quota.py` before submitting), so even the upper bound fits.
