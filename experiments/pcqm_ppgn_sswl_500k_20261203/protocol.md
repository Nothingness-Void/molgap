# PPGN and SSWL full-capacity pairs at 500K (preregistration)

Written before any 500K training. Pure 2D. Target: gap (eV), PubChemQC B3LYP, ordinary molecules.
No result is read until the runs finish.

## Question and decision

At 100K, both mechanisms beat their same-job control but trailed GPT-T, and both dev curves still fell
at passes 40-60 while the cosine LR went to zero. Two things could cause that fall: the LR annealing,
or optimization that is still unfinished at a nonzero LR. The hold arms test only that narrower point; they do
not measure data saturation as such. This run decides one thing:

**Do we scale PPGN and/or SSWL further (more rows, more passes, wider), or stop?**

| Arm | Question it answers |
|---|---|
| `ppgn_matmul`, `ppgn_separable` | Does the matmul effect (-15.6 meV at 100K) survive 5x rows? |
| `sswl_dual`, `sswl_single` | Does the second-axis effect (-5.8 meV at 100K) survive 5x rows? |
| `ppgn_matmul_hold`, `sswl_dual_hold` | Is optimization at a held LR unfinished, or is the late-third fall LR annealing? |

The two hold arms are the only LR-vs-data control. Each is a branch, not a full run: it restarts from
its base arm's pass-40 snapshot (EMA, weights, optimizer) and keeps the pass-40 LR (0.28 of peak) for
passes 41-60 instead of annealing to zero. It costs one third of a full arm and shares passes 1-40 with
its base, so it changes only the last third. We keep it because without it a "still falling" curve cannot
decide scale-up. We do not run hold arms for the controls: they answer no separate decision.

## Data and roles

Train rows 0-499,999 and development rows 500,000-549,999 of the fixed 500K dataset
(`pcqm4mv2-ogb-fixed-500k-scnet-v1`, read-only mount, manifest SHA-256
`630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751`, every shard hash checked). Seed 42.
Dev predictions are saved every pass.

**Protected roles.** `tail_holdout_v1` (rows 3,250,000-3,378,605), official valid and test are never read,
tuned on, selected on or uploaded. This protocol uses development rows only for every arm comparison,
curve reading and checkpoint choice. If a final checkpoint is ever scored on the tail set, that happens once,
offline, through `platforms/local/pcqm_tail_holdout_eval.py`, after the decision below, and never changes it.
**Checkpoint rule:** the fixed endpoint, the pass-60 EMA. Nobody picks a "best" pass by dev or tail score.
The runner keeps no best-pass state. Pass 40 (2P/3) is a fixed reading point, not a pick.

## Recipe (unchanged from the accepted 100K screens except rows and passes)

Models are byte-for-byte the 100K models (`models.py`; 2,252,033 / 2,252,033 and 2,063,022 / 2,063,094
parameters). Batch 128, FP32, AdamW weight decay 0.05, 4 warmup passes then cosine to zero, EMA 0.999,
DropPath 0.10, 60 passes. PPGN peak LR 0.002 on the raw gap; SSWL peak LR 0.001 with target centering.
Deviation from the 100K runners: batch order and DropPath use a per-pass seed (42 + pass) so a resumed
run reproduces an uninterrupted one bit for bit (checked locally). 60 passes equals the 100K pass count and
the 60-pass GPT-T 500K references; exposure is 30.0 M row presentations against 6.0 M at 100K.

## Preregistered readout (development rows, fixed endpoints, P = 60)

Notation: `M(k)` is the dev MAE of the EMA after pass k. Intervals are paired row bootstrap, 2,000
resamples, seed 42, percentile 95%. The bootstrap measures dev-row sampling only, not training randomness.
One seed per arm. For training noise the nearest evidence is the 500K GPT-T init-noise study (SD 0.520 meV,
range 1.332 meV; `experiments/pcqm_fast_engine_500k_ims_20261125/protocol.md` line 34, citing
`experiments/pcqm_gptrans_pairnorm_init_noise_500k/decision.md`); those are other models, so no threshold
below is set under 3 meV.

100K references (meV) and their sources, all on branch `archive`: `E_100K` = -15.599 (PPGN) and -5.809 (SSWL) from
`experiments/pcqm_{ppgn,sswl}_fullcap_100k_20261202/decision.md`; `L_100K` = M(40) - M(60) = 7.844 (PPGN matmul,
190.442 to 182.598, decision.md) and 3.322 (SSWL dual, 192.995 to 189.673,
`evidence/paired_pass_metrics.json`); 100K ratio to GPT-T 1.170 (PPGN) and 1.215 (SSWL), decision.md tables.

Material threshold, used everywhere: `T(x) = max(3 meV, 0.5 |x|)`. The value 1 meV appears only as the "near zero"
test in rule 2.

1. **Pair effect** `E = M_cand(60) - M_ctrl(60)` (cand = matmul or dual). Label:
   - `reversed`: CI wholly above 0.
   - `gone`: CI contains 0.
   - `shrunk`: CI wholly below 0 and `|E| < T(E_100K)` (PPGN 7.8, SSWL 3.0).
   - `retained`: CI wholly below 0 and `T(E_100K) <= |E| < |E_100K|`.
   - `grown`: CI wholly below 0 and `|E| >= |E_100K|`.
2. **Is optimization at this LR unfinished?** `L = M(40) - M(60)` for the candidate arm (CI), `H = M(40) - M_hold(60)`
   (CI), `A = M_hold(60) - M(60)` (the annealing benefit). `T_H = max(3 meV, 0.5 L_100K)` (PPGN 3.9, SSWL 3.0).
   - `not_annealing_only`: the CI of H is wholly above 0 and `H >= T_H`.
   - `annealing_driven`: `H < 1 meV` and `A >= 0.5 L` and `L >= 3 meV`.
   - `mixed`: anything else.
   SSWL's power is low: `L_100K` is 3.3 meV and `T_H` is 3.0, so a real but small effect can land in `mixed`.
3. **Versus GPT-T at equal passes** (candidate arm). Denominator: 60-pass GPT-T 500K single model `fast_500k_s42`,
   dev MAE 101.97 meV (`D:/molgap-artifacts/dev_pred_backfill_20261129/headroom_plus.json`). `r = M_cand(60) / 101.97`.
   `closes`: `r <= 1.10`. `keeps_pace`: `1.10 < r <= r_100K`. `falls_behind`: `r > r_100K`. Context only, not a
   paired test (architecture and schedule differ).
4. **Decision** per family, by truth table. `SCALE` = one scale-up step (rows, passes or width) may be proposed.
   `STOP` = no scale-up. `INCONCLUSIVE` = no scale-up and nothing is released.

| Rule 1 | Rule 2 | Rule 3 | Decision |
|---|---|---|---|
| `retained` or `grown` | `not_annealing_only` | `closes` or `keeps_pace` | `SCALE` |
| `retained` or `grown` | `not_annealing_only` | `falls_behind` | `INCONCLUSIVE` |
| `retained` or `grown` | `annealing_driven` | `falls_behind` | `STOP` |
| `retained` or `grown` | `annealing_driven` | `closes` or `keeps_pace` | `INCONCLUSIVE` |
| `retained` or `grown` | `mixed` | any | `INCONCLUSIVE` |
| `shrunk` | any | any | `INCONCLUSIVE` |
| `gone` or `reversed` | any | any | `STOP` |

`mixed` never scales. No rule stops a run early on a partial curve: every run trains all 60 passes. The only
interruption is the platform wall limit, after which the same run resumes from its checkpoint (README).

## Cost and why this size

T4 pass time at 100K (accepted runs): PPGN matmul 55.98 s, separable 46.65 s, SSWL dual 34.60 s,
single 32.37 s. Five-fold extrapolation (conservative, since dev evaluation does not grow): 280 / 233 /
173 / 162 s per pass. Arm hours at 60 passes: 4.67 / 3.88 / 2.88 / 2.70. Hold arms (20 passes): 1.56 and 0.96.

Two Kaggle T4x2 sessions (quota is billed as the whole session's wall time). Each session puts the candidate
and the control on separate GPUs and runs them at the same time; a hold arm follows its base arm on the same GPU.

| Session | GPU 0 | GPU 1 | Session wall |
|---|---|---|---|
| PPGN | `ppgn_matmul` then `ppgn_matmul_hold`: 6.22 h | `ppgn_separable`: 3.88 h | 6.22 h |
| SSWL | `sswl_dual` then `sswl_dual_hold`: 3.84 h | `sswl_single`: 2.70 h | 3.84 h |

Quota billed: 10.1 h at the 5x figures, about 8.9 h if dev evaluation is as cheap as at 100K. Rejected: separate
full-length LR-floor arms (+7.6 h for the same readout), 100K re-runs, and a second seed (add only if rule 4
lands `INCONCLUSIVE` and a person authorizes it). Single-GPU sessions would bill 16.6 h.
