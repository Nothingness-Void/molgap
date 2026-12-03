# Primitive-keyed atom attention at 100K (preregistration, design stage)

Written before any training. Pure 2D inference. Target: gap (eV), PubChemQC B3LYP. Nothing has run, nothing is
submitted. [README.md](README.md) owns the evidence review, the mechanism and the questions for the user; this file
owns the rules. Code beyond `models.py` is not written yet (see README, "Next steps").

## Question and decision

Observed deficiency (descriptive, post hoc, non-protected rows 500,000-569,999, 70,000 rows; re-derived in
[evidence/hard_points_repro.json](evidence/hard_points_repro.json)): the P1 500K pure-2D model errs most on
molecules without an aromatic ring (matched +60 meV), acyclic molecules (+28), rings of 7+ atoms (+35), stereo C=C
(+21), C=N/N=N (+11) and secondary amines (+11). A 3D oracle does not cure them. Carboxylic acids (+56) and
tertiary amines (+21) are mostly cured by 3D, so they are conformation-limited, not representation-limited.

**Question.** Does letting atoms attend to bond tokens and radius-1 group tokens (keys and values carry bond and
group identity) beat the same backbone that attends to atom tokens, and does the gain sit on the hard classes?

Decision it changes: `ADVANCE` allows one paired 500K proposal (needs separate user authority). Anything else ends
this route at 100K. A positive 100K effect alone never advances: PPGN's 100K effect (-15.6 meV) was gone at 500K
(`T-pcqm-ppgn-500k-20261203-s42`, E = +0.152 meV, `STOP`), so the absolute bar below is part of the gate.

## Arms (one T4 each, one Kaggle T4x2 session, run at the same time)

| Arm | Model | What it tests |
|---|---|---|
| 1 `primitive` | `HardMolBackbone("primitive")`, 5,039,169 parameters | Keys and values from bond tokens (heads 0-3) and radius-1 group tokens (heads 4-7) |
| 2 `atom` | `HardMolBackbone("atom")`, 5,045,505 parameters (+0.13 %) | Same heads, softmaxes, distance bias, query/output maps; keys and values from atom states; bond type reachable as a bias on bonded atom pairs; FFN widened 512 to 1088 to match parameters |

Arm 2 removes bonds and groups as key/value carriers and keeps bond information. It is a mechanism control, not a
GPT-T stand-in. The LR-hold branch is not in this design (README, question 3). A branch inside an arm is not an arm.
The reference below is cited, not retrained.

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
validation, and rules R1-R3 use no slice. Rows 550,000-569,999 are not in any Kaggle mount.

## Recipe (identical for both arms; not tuned)

Batch 128 (781 steps per pass), FP32, no TF32, AdamW (fused) weight decay 0.05, peak LR 0.001, 4 warmup passes then
cosine to zero over 60 passes, EMA 0.999 per update, DropPath 0.10 on both residual branches, L1 loss on the gap
centered by the train mean, 60 passes (46,860 updates, 6.0 M presentations). Batch order and DropPath use a
per-pass seed (42 + pass), identical across arms, so a resumed run equals an uninterrupted one. Atom embedding and
readout are built first, so they start from the same values in both arms (checked by `check_model.py`). No early stop, no best-pass state. The only interruption is the
platform wall limit, after which the same run resumes from its checkpoint.

## Fixed readings (development rows, EMA, never a pick)

`M_a(k)` is the dev MAE of the EMA after pass k of arm a. Fixed readings: k = 20, 40, 60. Intervals: paired row
bootstrap, 2,000 resamples, seed 42, percentile 95 %. The bootstrap measures dev-row sampling only, not training
randomness.

**Threshold `T = 3 meV`.** Source: RML `pcqm-k1-init-noise-100k` (seed 43 and 44 inits differ from seed 42 by -1.63 and
-0.65 meV, `experiments/pcqm_k1_init_noise_100k/decision.md`) and `pcqm-gptrans-pairnorm-init-noise-500k` (five-init
range 1.332 meV, SD 0.520 meV, `experiments/pcqm_gptrans_pairnorm_init_noise_500k/decision.md`). Those are other models.
3 meV is 1.8 times the largest 100K init gap seen. This architecture's own init noise is unmeasured.

**Reference** `R = 156.090 meV`: the 100K-trained GPT-T checkpoint `best_model.pt` of the reference arm of
`experiments/pcqm_gptrans_centered_logits_100k_kaggle1_pair` (SHA-256 `a06f1f163dc6...d0565`, 100,000 train rows),
evaluated frozen on rows 500,000-549,999 in a post hoc probe (`archive:experiments/pcqm_ppgn_100k_20261201/evidence/residuals.json`,
`"posthoc": true`, `GPT-T.results.pass60.reference_mae_meV`; reused in `archive:experiments/pcqm_ppgn_fullcap_100k_20261202/decision.md`).
It is not RML's strict reference `TB-gptrans-t-100k-v4-reference` (that one is on rows 100,000-149,999). Context rows from
the same file: GPT-T `pair_update_norm` 150.981, PPGN 182.598, SSWL 189.673. Do not use 139.440 (`pair_update_norm` on rows
100,000-149,999). R enters only as an absolute ratio bar (rule 2). The paired mechanism test is arm 1 against arm 2 in
the same kernel, so no same-kernel GPT-T run is needed; one would be needed only for a paired promotion claim against
GPT-T, which this screen does not make.

## Rules

1. **Mechanism effect** `E = M_1(60) - M_2(60)` with CI. `reversed`: CI wholly above 0. `gone`: CI contains 0.
   `small`: CI wholly below 0 and `|E| < T`. `real`: CI wholly below 0 and `|E| >= T`.
2. **Absolute bar** `r = M_1(60) / R`. `competitive`: `r <= 1.10` (M_1 <= 171.70). `behind`: `1.10 < r <= 1.17`.
   `severe`: `r > 1.17` (M_1 > 182.62, worse than PPGN at 100K). 1.10 is the repository's "closes" line (PPGN/SSWL 500K
   protocol, rule 3); 1.17 is PPGN's 100K ratio, a route that then stopped. `severe` is the underfit signature of
   unified-GT (+65.5), standalone TokenGT (+67.8), GECO (+28.3), GRIT (+14.5): the paired E is then not interpretable.
3. **Curve shape** from fixed readings. Gain path `G(k) = M_2(k) - M_1(k)`. `fades`: `G(20) - G(60) >= T`.
   `grows`: `G(60) - G(20) >= T`. `stable`: otherwise. Late fall `L_a = M_a(40) - M_a(60)`; `falling` if `L_1 >= T`.
   `falling` is reported. It is not used as a gate, because no hold branch exists to separate annealing from
   unfinished learning.
4. **Where the gain sits** (label-free slice membership frozen in `slice_membership.json`, SHA-256
   `112d7b016e90b8145ebfbb5f2077d4a48696ae59c6db056905009f2e9ba5c440`, rows 500,000-549,999, RDKit flags only, no gap).
   `E_h`: paired difference on `hard_union` (no aromatic ring, acyclic, ring >= 7, stereo C=C; 15,786 rows). `E_r`: on
   the other 34,214 rows. `D = E_h - E_r` with CI (same bootstrap draws). Labels, checked in this order, exclusive
   and exhaustive: `tradeoff` if `E_r >= +T`; else `not_targeted` if `E_h > -T`; else `targeted` if the CI of D is
   wholly below 0; else `general` (`E_h <= -T`, gain not shown to differ from the rest).
   Also reported, not gated: E on imine/azo, secondary amine, 2+ aromatic rings, and on the conformation-limited
   classes (carboxylic acid, tertiary amine) where the story predicts E near 0. All slices are descriptive and post hoc.

## Truth table (arm 1 decision)

| Rule 2 | Rule 1 | Rule 3 | Rule 4 | Decision |
|---|---|---|---|---|
| `severe` | any | any | any | `STOP` (outcome `NEGATIVE_UNDER_CONTRACT`) |
| any | `gone` or `reversed` | any | any | `STOP` |
| any | `small` | any | any | `INCONCLUSIVE` |
| `behind` | `real` | any | any | `INCONCLUSIVE` (beats control, too far from GPT-T: no 500K) |
| `competitive` | `real` | `fades` | any | `INCONCLUSIVE` |
| `competitive` | `real` | `stable` or `grows` | `not_targeted` or `tradeoff` | `INCONCLUSIVE` |
| `competitive` | `real` | `stable` or `grows` | `targeted` or `general` | `ADVANCE` |

`INCONCLUSIVE` and `STOP` release nothing; no seed, schedule, width or scale repeat is allowed after either. If
arm 2 is itself `competitive` while `E` is `gone`, the specialisation claim stops; arm 2's result is recorded as an
observation and does not open a new run by itself. Arm 2's record is the control (`CLOSED`).

## Cost (T4 extrapolation, uncertain)

Local forward+backward on the RTX 5060 (batch 128 of real train rows, no optimizer): primitive 30.5 ms, atom 26.6 ms,
PPGN matmul 45.8 ms, SSWL dual 24.4 ms. Scaling by the accepted T4 100K pass times (PPGN 55.98 s, SSWL 34.60 s) gives
about 37-43 s per pass for arm 1; planned 45 s with optimizer, EMA and dev evaluation. 60 passes: 0.75 h. With data
load, planned session wall 0.85 h (plausible range 0.6-1.4 h); billed as the whole 2xT4 session. A hold branch on both
arms would add about 0.28 h. The estimate rests on a timing ratio measured on a different GPU (RTX 5060) and could be off by 40 %.
