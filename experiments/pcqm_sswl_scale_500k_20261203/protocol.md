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
batch order, seed) and the data are the small run's. Nothing else moves, except the three engine differences listed under
"Preregistered differences".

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
  and the local probe shows none either. The expected value of scale-up is **limited**; the run is a cheap check (one session) rather than a bet. If it lands `STOP`, the small SSWL is data-limited and
  more rows, not more parameters, is the lever (100K -> 500K moved SSWL by 74 meV).

## Data and roles

Train rows 0-499,999 and development rows 500,000-549,999 of the fixed 500K dataset (`pcqm4mv2-ogb-fixed-500k-scnet-v1`, read-only
mount, manifest SHA-256 `630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`, every shard hash checked). Seed 42. Dev predictions are saved every pass.

**Protected roles.** `tail_holdout_v1` (rows 3,250,000-3,378,605), official valid and test are never read, tuned on, selected on or uploaded, and
no `tail_eval.json` exists or will be made by this experiment. Every comparison, curve reading and diagnosis uses development rows only.
No arm, pass or checkpoint is picked by any validation score. The endpoint is the fixed pass-60 EMA; pass 40 (2P/3) is a fixed
reading point, not a pick. The runner keeps no best-pass state.

## Arms (capacity only)

| Arm | Node width d / pair p / depth / node FFN | Parameters | x small | x GPT-T |
|---|---|---:|---:|---:|
| small (cited; and `sswl_small` as same-kernel control) | 128 / 24 / 6 / 1152 | 2,063,022 | 1.00 | 0.35 |
| `sswl_m` (GPT-T class) | 192 / 32 / 8 / 1728 | 6,067,774 | 2.94 | 1.03 |
| `sswl_x` (about 5x small) | 256 / 48 / 8 / 2304 | 10,855,198 | 5.26 | 1.85 |

Width scaled by 1.5 (m) and 2.0 (x) on d and FFN (FFN stays 9 d); depth 6 -> 8 for both. The pair width is 24 -> 32 (m) and 24 -> 48 (x): m uses 32
rather than the proportional 36 because 36 is not a multiple of 8 and ran about 1.5x slower locally (see "Cost"). "About 5x" is measured against
the small SSWL; x is 1.85x GPT-T. Five times GPT-T (about 29M) is a different configuration and is not run.
`sswl_m_hold` and `sswl_x_hold` branch from pass 40 and keep that pass's LR (0.283 of peak) for passes 41-60, exactly as the small hold arm did.
`sswl_small` and `sswl_small_hold` rerun the small model in this kernel (same mode, same code) as the same-kernel control.
Recipe for every arm: batch 128, AdamW weight decay 0.05, peak LR 0.001, 4 warmup passes then cosine to zero, EMA 0.999, DropPath 0.10, 60 passes,
target centering, seed 42. **No LR change for the larger models**; an LR that suits 2M parameters may not suit 11M. This is a known risk, not an
adjustment, and a non-finite loss stops the arm with an error (no retry at another LR without a person's authority).

## Preregistered differences from the accepted small run (`experiments/pcqm_ppgn_sswl_500k_20261203/run.py`)

1. **Whole-step CUDA graphs** (forward, backward, loss) per padded-size and batch-size shape, plus device-side batch gather. Optimizer and EMA stay eager.
   Local check: identical to the eager reference to every printed digit (train and dev MAE, 6 passes) and the eager reference equals the accepted runner.
   Local speed 1.19x on small, 1.08x on an m variant (pair width 36), 1.06x on x (GPU-bound, so graphs gain little; below the 1.5x adoption bar, kept because it is exact).
2. **fp16 autocast** with a device-side dynamic loss scaler (start 2^12, skipped non-finite steps counted in the log), EMA and dev evaluation under
   the same autocast. T4 has no bf16. Local speed over eager fp32: 1.88x small, 2.0x m, 2.1x x. **It does not meet the repository's
   0.5 meV equivalence bar** (50K rows, 8 passes, same seed: dev MAE -4.0 to +2.3 meV against the fp32 reference, +1.8 meV at pass 8; a mere change of
   the DropPath stream moves it -10.8 to +6.9 meV, -0.7 at pass 8, in the same regime). Therefore the fp16 run carries its own same-kernel small control (`sswl_small`, `sswl_small_hold`)
   and the primary reference is that control, not the cited fp32 number. The cited fp32 115.335 is still printed, with the difference.
3. **Dev evaluation in batches of 512** (was 128). Row-wise maths, no effect on predictions beyond kernel choice.
4. Per-pass DropPath/batch seed `42 + pass` as in the small run; resume equivalence is re-checked locally (README).
5. Fallback, pre-declared: `build.py ... --fp32` pins the exact fp32 graph path and runs `sswl_m` and the same-kernel small control only.

## Preregistered readout (development rows, fixed endpoints, P = 60)

`M(k)` is the EMA dev MAE after pass k; intervals are paired row bootstrap (2,000 resamples, seed 42, percentile 95%) over the 50,000 dev rows: they measure
row sampling, not training noise. One seed per arm. The nearest noise evidence is the 500K GPT-T init-noise study (SD 0.520 meV, range 1.332 meV;
`experiments/pcqm_fast_engine_500k_ims_20261125/protocol.md`), so no threshold is below 3 meV. Material threshold `T(x) = max(3 meV, 0.5 |x|)`.

Reference `S`: the same-kernel `sswl_small` / `sswl_small_hold` when present, else the cited accepted run (`sswl_dual` 121.047 at pass 40, 115.335 at pass 60;
held-LR 118.702). `E_ref = 101.972 - 115.335 = -13.363` meV, the whole distance to GPT-T, so `T(E_ref) = 6.68` meV.

1. **Annealed capacity effect** `E = M_arm(60) - M_S(60)`.
   `reversed`: CI wholly above 0. `gone`: CI contains 0. `below_floor`: CI wholly below 0 and `|E| < 3`. `partial`: CI wholly below 0 and `3 <= |E| < 6.68`.
   `material`: CI wholly below 0 and `|E| >= 6.68`.
2. **Capacity versus annealing** (the learning-rate-held control). `C40 = M_arm(40) - M_S(40)` (before annealing), `CH = M_arm_hold(60) - M_S_hold(60)` (LR held at 0.283 of peak,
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
| `below_floor`, `gone`, `reversed` | any | any | `STOP`: capacity is not the bottleneck; the small model is data-limited at this scale |

No rule stops a run early on a partial curve: every arm trains all 60 passes. The only interruption is the platform wall limit, after which the same run resumes from its checkpoint.
`sswl_m` is the primary question; `sswl_x` is read the same way and only changes the answer to "how much" (m `STOP` with x `material` is reported as such and is not a `SCALE`).

## Cost and layout

T4 time per pass is extrapolated from local RTX 5060 timings (`evidence/local_timing.json`, 20,000 train + 20,000 dev rows per pass, scaled by 19.38 = (500,000 + 50,000/3) / (20,000 + 20,000/3), dev evaluation counted as one third of a train row). Low = the small model's T4/5060 ratio (1.52, from the accepted T4 run: 150.6 s/pass against 99.2 s predicted locally);
high = 2.4 (compute-bound scaling, 8.1 vs 19 TFLOPS). Seconds per pass on T4 (500K rows, dev included):

| Arm | fp16 graph, low-high | fp32 graph, low-high |
|---|---:|---:|
| small | 80 - 127 | 127 - 200 |
| m | 135 - 213 | 233 - 368 |
| x | 176 - 278 | 354 - 559 |

One T4x2 session, one chain per GPU (a hold arm is 20 passes, so a chain is 80 pass-equivalents):

| GPU 0 | GPU 1 | Session wall (billed) |
|---|---|---|
| `sswl_m`, `sswl_m_hold`, `sswl_small`, `sswl_small_hold`: 4.8 - 7.5 h | `sswl_x`, `sswl_x_hold`: 3.9 - 6.2 h | 4.8 - 7.5 h (fp16, default) |
| `sswl_m`, `sswl_m_hold`: 5.2 - 8.2 h | `sswl_small`, `sswl_small_hold`: 2.8 - 4.4 h | 5.2 - 8.2 h (fp32 fallback) |

Quota billed is the session wall (quickstart). A worker pauses cleanly after the pass that crosses 9.5 h (`PAUSED.json`) and a resume kernel continues from the checkpoint; the high
estimates are below that cap, and the arms are ordered so a pause drops the control last-but-one, never the primary arm. Dropping the same-kernel control saves 0.9 - 1.3 h of wall (fp16).
Rejected: a second seed (add only if rule 4 lands `INCONCLUSIVE` and a person authorizes), a different LR for larger models, 100K re-runs, new GPT-T baselines.
