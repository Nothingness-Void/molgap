# SSWL capacity scale-up at 500K (preregistration)

Written before any 500K training of these arms. Pure 2D. Target: gap (eV), PubChemQC B3LYP, ordinary molecules.
Candidate stage: this branch adds only `experiments/pcqm_sswl_scale_500k_20261203/`; no shared code, test or document changes.
No result of these arms is read until the runs finish.

## Question and decision

At 500K rows the accepted small SSWL (2,063,022 parameters, dual axis) reached 115.335 meV dev MAE at pass 60, against 189.673 meV
at 100K. GPT-T (12 layers x 256, 5,871,201 parameters, the model behind the full-scale GPT-T s42 run) reached 101.972 meV on the same rows. The user suspects the small
model lacks parameters. This run changes **only capacity** (node width, pair width, depth, node FFN) and decides one thing:

**Does a GPT-T-sized SSWL (and a ~1.8x larger one) beat the small SSWL at 500K enough to justify a further capacity or
data scale-up, or is the small model data-limited?**

The mechanism (bond-local dual-axis pair updates, virtual node, readout), the recipe (LR, warmup, EMA, weight decay, DropPath,
batch order, seed) and the data are the small run's. Nothing else moves, except the engine differences listed under
"Preregistered differences". **Terms:** an *arm* is one whole experiment on one T4 of the slot (a slot is a full T4x2 session = 2 arms); a *hold stage* is the
20-pass branch inside an arm, not an arm. Both arms are candidates. There is no reference arm: the reference is the accepted small SSWL run, cited below.

## Evidence review (RML and records, before any run)

- `rml lookup --family sswl` (with `--ref codex/exp/ppgn-sswl-500k-20261203`): one SSWL trajectory, `T-pcqm-sswl-500k-20261203-s42`,
  `INCONCLUSIVE` (pair effect -3.337 meV retained; held-LR test `mixed`). No SSWL capacity trajectory exists. The branch is not yet merged, so the
  RML on `molgap-desktop` does not list it. `rml levers --family sswl` returns no rows.
- Related capacity trajectories (other families): GPT-T width/FFN 500K `TB-pcqm-gptrans-width-500k-20261117` `INCONCLUSIVE` (`discriminator_missing`);
  GPT-T 12x384 not better than 12x256 at 500K and 16x256 0.71 meV better than 12x384 (below a 3 meV gate; `experiments/pcqm_single_model_total_budget/terminal_decision.md`);
  GPT-T 20 layers at 200 passes `NEGATIVE_UNDER_CONTRACT` (`below_gate`); GINE hidden 192/384 at 100K `NEGATIVE_UNDER_CONTRACT`; K1 slot width96 `NEGATIVE_UNDER_CONTRACT`.
  On the same dev rows, GPT-T 500K dev MAE (final EMA, meV): 12x256 5.87M 104.625 (R42), 20 layers 9.53M 104.631 (L2042), width 320 8.83M 105.230 (W32042).
  More parameters bought GPT-T nothing at 500K. This is the strongest prior against a large SSWL gain, and it is why this run keeps the threshold materially high.
- Small SSWL curve (accepted run; train and dev both scored in eval mode on the saved EMA checkpoints, `evidence/capacity_check.json`):
  pass 40 train rows 0-49,999 115.31, dev 121.05; pass 60 train 96.64, dev 115.33 meV. The gap opens during annealing (5.7 -> 18.7 meV) while
  train error stays far above zero. The small model is not memorizing, and it is not clearly capacity-bound either: the first (reading
  below) says what the local probes add. The logged `train_mae_eV` is a DropPath-on running mean and is not used as a fit measure.
- Curve slope of small SSWL: dev falls 5.7 meV over passes 40-60 (`L`), the held-LR branch falls 2.3 meV over the same passes (`H`).

- Local capacity probe (planning only, `evidence/local_probe.json`; 50,000 train rows, 12 passes, same seed and recipe, fp16 graph path): dev MAE after pass 12
  was 283.25 (small), 283.49 (m, 6.07M), 282.09 (x, 10.9M) meV, and eval-mode train MAE 226.3 / 221.4 / 219.1 meV. The larger models fall faster in passes 2-4
  (small 748 at pass 2, m 540, x 534) but the three curves meet by pass 9 and their last-four-pass slopes are the same (-24.8, -21.5, -22.7 meV). At this budget (about 2% of the real
  exposure) capacity buys speed early and no endpoint gain. The probe cannot see a gain that appears only after hundreds of thousands of rows are fitted; it is a reason for low expectation, not a verdict.
- Reading: the small model is not memorizing (train error 96.6 meV at pass 60) yet generalizes with an 18.7 meV gap, GPT-T showed no capacity gain at this data scale,
  and the local probe shows none either. The expected value of scale-up is **limited**; the run is a cheap check (one session) rather than a bet. If it lands `STOP`, capacity is not the lever at this recipe; whether the cause is data
  (more rows, 100K -> 500K moved SSWL by 74 meV) or the shared learning rate is read from the attribution rule below, not assumed.

## Data and roles

Train rows 0-499,999 and development rows 500,000-549,999 of the fixed 500K dataset (`pcqm4mv2-ogb-fixed-500k-scnet-v1`, read-only
mount, manifest SHA-256 `630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`, every shard hash checked). Seed 42. Dev predictions are saved every pass.

**Protected roles.** `tail_holdout_v1` (rows 3,250,000-3,378,605), official valid and test are never read, tuned on, selected on or uploaded, and
the kernel and `analyze.py` never read the tail. The one offline score per final checkpoint that AGENTS.md allows
(`platforms/local/pcqm_tail_holdout_eval.py`) comes after the verdict and enters no rule. Every comparison, curve reading and diagnosis uses development rows only
(the attribution rule below also reads train rows 0-49,999, which are not protected).
No arm, pass or checkpoint is picked by any validation score. The endpoint is the fixed pass-60 EMA; pass 40 (2P/3) is a fixed
reading point, not a pick. The runner keeps no best-pass state.

## Arms (capacity only)

| Arm (one T4) | Node width d / pair p / depth / node FFN | Parameters | x small | x GPT-T |
|---|---|---:|---:|---:|
| 1: `sswl_m` (GPT-T class), 60 passes, then hold stage `sswl_m_hold` | 192 / 32 / 8 / 1728 | 6,067,774 | 2.94 | 1.03 |
| 2: `sswl_x` (about 5x small), 60 passes, then hold stage `sswl_x_hold` | 256 / 48 / 8 / 2304 | 10,855,198 | 5.26 | 1.85 |
| Reference, cited and not rerun: accepted `sswl_dual` and `sswl_dual_hold` | 128 / 24 / 6 / 1152 | 2,063,022 | 1.00 | 0.35 |

Width scaled by 1.5 (m) and 2.0 (x) on d and FFN (FFN stays 9 d); depth 6 -> 8 for both. The pair width is 24 -> 32 (m) and 24 -> 48 (x): m uses 32
rather than the proportional 36 because 36 is not a multiple of 8 and ran about 1.5x slower locally. "About 5x" is measured against
the small SSWL; x is 1.85x GPT-T. Five times GPT-T (about 29M) is a different configuration and is not run.
A hold stage branches from its arm's pass-40 snapshot (EMA, weights, optimizer) and keeps that pass's LR (0.283 of peak) for passes 41-60, exactly as the small hold stage did.
Recipe for every arm: batch 128, AdamW weight decay 0.05, peak LR 0.001, 4 warmup passes then cosine to zero, EMA 0.999, DropPath 0.10, 60 passes,
target centering, seed 42, **fp32**, the reference's mode. **No LR change for the larger models**: an LR that suits 2M parameters may not suit 11M. This is a known risk, not an
adjustment, and a non-finite loss stops the arm with an error (no retry at another LR without a person's authority).

**Reference inputs of the truth table** (accepted run, fp32, seed 42, same rows, same protocol; branch `codex/exp/ppgn-sswl-500k-20261203` at `96da4a684`):
`sswl_dual` M(40) = 121.047, M(60) = 115.335 meV; `sswl_dual_hold` M(60) = 118.702 meV. Files, SHA-256 and the reproduction check are in
`evidence/reference_reproduction.json`; the retrieved copy is `D:/molgap-artifacts/ppgn-sswl-500k-20261203/retrieved-b/` and its 152-file hashes are in that branch's
`experiments/pcqm_ppgn_sswl_500k_20261203/evidence/retrieval_b.json`. **Reproduction:** this directory's `models.py` (config `small`) strict-loads the accepted
pass-40 and pass-60 EMA weights and scores 121.0474 and 115.3348 meV, the logged values, with a maximum difference of 1.9e-6 eV from the saved dev predictions
(`evidence/capacity_check.json`). So the model code is numerically the reference's. The training path (CUDA graph) matches the accepted runner to every printed digit over 20,000 rows and 6 passes
(`evidence/equivalence.json`); a full 60-pass reproduction was not run, so a residual run-to-run difference on the real T4s is the one thing not shown.

## Preregistered differences from the accepted small run (`experiments/pcqm_ppgn_sswl_500k_20261203/run.py`)

1. **Whole-step CUDA graphs** (forward, backward, loss) per padded-size and batch-size shape, with device-side batch gather. Optimizer and EMA stay eager.
   The fp32 graph path equals the eager path, and the eager path equals the accepted runner, to every printed digit of train and dev MAE (20,000 rows, 6 passes).
   **Speed: only 1.06x to 1.19x locally** (small 1.19x, an m variant 1.08x, x 1.06x), below the 1.5x adoption bar. It is kept because it is exact and free, not because it is fast; the GPU is the limit.
2. **Dev evaluation in batches of 512** (was 128). Row-wise maths, no effect on predictions beyond kernel choice (1.9e-6 eV on the reference checkpoints).
3. Per-pass DropPath/batch seed `42 + pass`, as in the accepted run; kill-and-restart equality is re-checked locally (README).
4. **fp16 option (off by default).** `build.py --fp16` pins fp16 autocast with a device-side loss scaler (T4 has no bf16). It is about 1.9-2.1x faster locally but does **not** meet the repository's
   0.5 meV equivalence bar (50,000 rows, 8 passes, same seed: dev MAE -4.0 to +2.3 meV against the fp32 reference, +1.8 at pass 8; a DropPath-stream change alone moves it -10.8 to +6.9 meV).
   **Using fp16 therefore requires the same-kernel small control** (`sswl_small` and its hold stage, a third run on T4 #0, 1.8-2.8 h more wall), which becomes the primary reference, with the
   cited fp32 number printed beside it. Without that control an fp16 result must not be read.

## Preregistered readout (development rows, fixed endpoints, P = 60)

`M(k)` is the EMA dev MAE after pass k; intervals are paired row bootstrap (2,000 resamples, seed 42, percentile 95%) over the 50,000 dev rows: they measure
row sampling, not training noise. One seed per arm. The nearest noise evidence is the 500K GPT-T init-noise study (SD 0.520 meV, range 1.332 meV;
`experiments/pcqm_fast_engine_500k_ims_20261125/protocol.md`), so no threshold is below 3 meV. Material threshold `T(x) = max(3 meV, 0.5 |x|)`.

Reference `S`: the cited accepted run (`sswl_dual` 121.047 at pass 40, 115.335 at pass 60; `sswl_dual_hold` 118.702 at pass 60), read from its saved dev predictions by `analyze.py`
(which checks that they reproduce those numbers). Only in the optional fp16 kernel is `S` the same-kernel control instead. `E_ref = 101.972 - 115.335 = -13.363` meV, the whole distance to GPT-T, so `T(E_ref) = 6.68` meV.

1. **Annealed capacity effect** `E = M_arm(60) - M_S(60)`.
   `reversed`: CI wholly above 0. `gone`: CI contains 0. `below_floor`: CI wholly below 0 and `|E| < 3`. `partial`: CI wholly below 0 and `3 <= |E| < 6.68`.
   `material`: CI wholly below 0 and `|E| >= 6.68`.
2. **Capacity versus annealing** (the hold stage, the learning-rate hold stage). `C40 = M_arm(40) - M_S(40)` (before annealing), `CH = M_arm_hold(60) - M_S_hold(60)` (LR held at 0.283 of peak,
   no annealing). Also reported: `L = M(40) - M(60)`, `A = M_hold(60) - M(60)` for the arm, against the small values `L_S`, `A_S` (`L_S = 5.713`, `A_S = 3.368` cited).
   `capacity_visible_without_annealing`: both C40 and CH have CI wholly below 0 and size at least 3 meV. `annealing_dependent`: rule 1 is `partial` or `material` but the
   previous condition fails (the gain appears only when the LR is annealed). `none`: otherwise.
3. **Versus GPT-T** (context, not a paired test): `parity` if `M_arm(60) <= 101.972 + 3`; `near` if `<= 1.10 x 101.972 = 112.17`; `behind` otherwise.
   Denominator: `fast_500k_s42`, 5,871,201 parameters, B128, 60 passes, fp16 engine, rows 0-499,999, dev rows 500,000-549,999 (dev row indices and targets checked equal, element for
   element, to the SSWL dev arrays). Other 500K GPT-T dev MAEs on the same rows: R42 104.625, R43 103.086, b1024 s42 104.767.
4. **Decision**, per arm:

| Rule 1 | Rule 2 | Rule 3 | Decision |
|---|---|---|---|
| `material` | `capacity_visible_without_annealing` | `parity` or `near` | `SCALE`: a further capacity or data step may be proposed |
| `material` | `capacity_visible_without_annealing` | `behind` | `INCONCLUSIVE` |
| `material` | `annealing_dependent` | any | `INCONCLUSIVE` |
| `partial` | any | any | `INCONCLUSIVE` |
| `below_floor`, `gone`, `reversed` | any | any | `STOP`: no development gain from capacity at this recipe; the cause is read from the attribution rule below |

No rule stops a run early on a partial curve: every arm trains all 60 passes. The only interruption is the platform wall limit, after which the same run resumes from its checkpoint.
**Experiment verdict (closure gate).** The gate accepts only `KEEP`, `STOP` and `INCONCLUSIVE` (`close_experiment_gate.py --verdict`), and does not know `SCALE`. The experiment
verdict is therefore the **m arm's decision** under one fixed mapping, made only to fit that vocabulary: `SCALE` -> `KEEP`, `INCONCLUSIVE` -> `INCONCLUSIVE`, `STOP` -> `STOP`.
The x arm only reports "how much": its decision, effects and intervals are printed (`x_report`) and never change the verdict. Every combination has one output:

| m decision | x decision | Experiment verdict |
|---|---|---|
| `SCALE` | any (`SCALE`, `INCONCLUSIVE`, `STOP`) | `KEEP` |
| `INCONCLUSIVE` | any | `INCONCLUSIVE` |
| `STOP` | any (including x `material`) | `STOP`, with the x result reported beside it; a person decides any follow-up |

**Attribution rule (only about why; never changes a decision or the verdict).** After retrieval, as a separate step outside the kernel, `train_fit_check.py` scores each base arm's pass-60 EMA
in eval mode on train rows 0-49,999 (not protected rows). The small model's value is 96.64 meV (`evidence/capacity_check.json`). For a `STOP` arm: if its train-row MAE is **not at least 3 meV below**
96.64 (above 93.64 meV), the attribution is `optimization_or_lr_confound` with status `insufficient_evidence`, and no text may call the result "data-limited": the larger model did not fit
the training rows better, so the shared learning rate or the 60-pass budget may have held it back. Only a train-row MAE of 93.64 meV or less together with no development gain supports `data_limited`.
Without the file the attribution is `pending_train_fit` (`insufficient_evidence`). `analyze.py --train-fit` prints the field per arm and in `experiment_verdict` (taken from m).

Arm 1 (`sswl_m`) is the primary question and sets the verdict; arm 2 (`sswl_x`) is read the same way and only answers "how much". Both are candidates; neither is a reference for the other.

## Cost, balance and the 9.5 h limit (fp32, default)

T4 time per pass is extrapolated from local RTX 5060 timings (`evidence/local_timing.json`, 20,000 train + 20,000 dev rows per pass, scaled by 19.38 = (500,000 + 50,000/3) / (20,000 + 20,000/3),
dev evaluation counted as one third of a train row), then multiplied by a T4/5060 ratio. Low = 1.52, the accepted small run (150.6 s per pass measured on the T4 against 99.2 s predicted locally).
High = 2.4, compute-bound scaling (8.1 against about 19 TFLOPS). The ratio comes from the small model only and the graph path was never timed on a T4, so a wider model could sit anywhere in or beyond this range.

| Arm | local graph s/pass | T4 s/pass, low - high | 60 passes | hold stage (20 passes) | arm total |
|---|---:|---:|---:|---:|---:|
| 1: `sswl_m` | 7.92 | 233 - 368 | 3.9 - 6.1 h | 1.3 - 2.0 h | 5.2 - 8.2 h |
| 2: `sswl_x` | 12.01 | 354 - 559 | 5.9 - 9.3 h | 2.0 - 3.1 h | 7.9 - 12.4 h |

**Balance.** The two chains are not balanced: arm 2 is about 1.5x arm 1 (7.9 - 12.4 h against 5.2 - 8.2 h), so the slot wall is arm 2's and T4 #0 idles for 2.7 - 4.2 h. The central estimate (ratio 1.95)
puts arm 2 at about 10.1 h. **The slot will probably cross the 9.5 h PAUSED limit in arm 2's hold stage**: it fits only near the low estimate (7.9 h); at the central estimate about 0.6 h of work is left; at the high estimate 2.9 h.
Billed quota is the slot wall (quickstart): 9.5 h plus a resume slot (start-up plus the remainder, about 1 - 3.5 h), or 7.9 h if the low estimate holds. A paused worker writes `<arm>/PAUSED.json`; the resume kernel continues from the checkpoint and was shown bit-exact locally.

Options (none changes a rule):

| Option | What changes | Wall | Cost of the option |
|---|---|---|---|
| A (default, as designed) | nothing; accept a resume slot for arm 2's hold stage if it pauses | 7.9 h (low) to 9.5 h + resume | Possible second slot; quota 9.5 h + 1 - 3.5 h at central to high |
| B | Run `sswl_x_hold` on T4 #0 after arm 1 finishes, from `sswl_x`'s pass-40 snapshot (written to the shared `/kaggle/working` of the same container, ready at 3.9 - 6.2 h, before arm 1 ends at 5.2 - 8.2 h) | 7.2 - 11.3 h, central about 9.1 h | The hold stage then runs on the other T4 of the same model; the same-card equality shown locally does not cover a card switch, and the arm definition changes. Needs a person's decision and a small `build.py` chain change |
| C | fp16 for both arms | 3.0 - 4.7 h (m), 3.9 - 6.2 h (x) | Not equivalent; requires the same-kernel small control (+1.8 - 2.8 h on T4 #0), slot wall 4.8 - 7.5 h |
| D | Shorten `sswl_x` or its hold stage | - | Changes rule 2 or the cost of the reading; not offered without a decision |

Rejected: a second seed (add only if rule 4 lands `INCONCLUSIVE` and a person authorizes), a different LR for larger models, 100K re-runs, new GPT-T baselines, a same-kernel small control in the default kernel.
