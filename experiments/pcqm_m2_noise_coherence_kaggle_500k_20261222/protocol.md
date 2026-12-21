# M2 pretraining noise: fragment-coherent noise (500K, Kaggle dual T4)

Frozen before any result. Status: PREPARED 2026-12-22. Nothing trained on Kaggle.
No tail row (3,250,000 and above), official valid or test row is read. Inference is pure 2D.

## Question

M2 is the back-end initialiser. It trains 50 passes on DFT distances plus noise. Today the noise is TGT Eq. 7 with length
nu = 1.0 A and per-atom std sigma = 0.15 A (`pcqm_tgt_neural_dist_500k_20261204/noise.py`). The front M1's real distance errors
are fragment-sized twists across rotatable bonds, not independent atom jitter. Does noise that moves whole fragments
(longer smoothing, or random torsions) give a better back end?

## Runs (one kernel, one lane per T4, account kaseichou)

Both lanes: backbone init seed 44, M2 50 passes, then C1 20 passes (stage B, batch-order seed 42, K=1 final EMA) on the
same frozen M1 front (`m1_heavy.pt`, file sha256 `cf926dfe...bf1d`, weight sha256 `39c5563b...5732`) as the four existing
members. No stage C. The paired control is member `m2s44` (same init seed 44, same C1 seed 42, member noise).

| Lane | Noise in M2 pretraining | Arm dir |
|---|---|---|
| `nu3` | smooth, nu = 3.0 A, sigma = 0.218 A | `M2_nu3` |
| `tors` | torsion: every rotatable bond turned by an angle with standard deviation 23 deg (theta = randn * tau), far side rigid | `M2_tors` |

Plan: nu3 4.6 + 2.57 h, tors 4.7 + 2.57 h; wall cap 10.5 h. Only the noise differs from the existing members.

Torsion noise: rotatable bond = single, non-ring bond whose two end atoms have degree >= 2 and no triple bond (SMARTS
`[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]`). Bond lengths and bond angles stay exact; only pairs three or more bonds apart move.
Molecules with no rotatable bond get no noise (10.8 %: 2165 of 20000 train molecules, `evidence/geometry.json`). The noise seed is `42 * 1000003 + step`, as before.

## Noise strength (audit, train rows only: `evidence/audit.json`, 6000 random train rows, every pair weighted equally)

Rule: pooled mean distance change of atom pairs >= 4 bonds apart must be within +-5 % of the member recipe
(nu = 1, sigma = 0.15: 0.1667 A). Result: nu3 sigma 0.218 gives 1.001, tors tau 23.0 deg gives 0.969 (on the 2000-row
stratified audit sample: 1.012 and 1.023). The torsion ratio by atom count is 0.82 (<= 12 atoms), 0.95 (13-16), 1.08
(17-20): one tau cannot match all three. Largest atom shift: smooth 1.1 A, torsion 13.6 A. Bonded and 1-3 distances
(2 bonds apart) change by 0.066 and 0.097 A for nu3, by 0 for tors; the member recipe changes them by 0.123 and 0.149 A.

## Gate (dev rows [501000, 550000), K=1 final EMA, no checkpoint picked)

Scorer: `score_noise_coherence.py`. delta = new lane minus an existing member (C1 seed 42), per-row absolute error in
meV; 95 % interval from `molgap.router.block_bootstrap_widest` with row blocks of 500, 1000 and 2000 (the widest).

- INVALID (not a kill): the lane's M2 gate-2 clean-distance MAE is outside [55, 60] meV, or the C1 stage did not finish
  20 passes, or the frozen M1 changed. A lane not finished is INCOMPLETE: resume, do not judge.
- PASS: point estimate <= 91.40 meV (best existing stage-B member 91.90 minus 0.5) AND the interval upper end of delta < 0
  against EACH of the four members `m2s42`..`m2s45`.
- KILL: point estimate >= 92.27 meV (mean of the four stage-B members is 92.266, rounded up to 92.27) OR (delta against `m2s44` > -0.5 meV AND its interval
  includes 0).
- INCONCLUSIVE: anything else.
- Secondary (reported, not a gate): `tors` minus `nu3` <= -0.5 meV with an interval that excludes 0 means
  fragment-coherent noise is a lead.

Thresholds were set on the four stage-B (C1 seed 42) members, recomputed from their saved dev predictions; the earlier
91.28 / 92.22 came from stage-C (C1 seed 43) members. The scorer prints the stage-C verdict as report-only.

## Limits

1. One init seed (44) and one C1 seed (42) per lane: the paired control gap includes the init and the GPU noise. Members
   `m2s42`..`m2s45` span 91.90-93.23 meV (stage B), so a gap under about 1 meV against one member is not a signal.
2. The two lanes also differ from the members in platform account only; GPU kernels are not deterministic.
3. One frozen front. A gain says nothing about independent fronts.
4. Torsion strength by atom count is not matched: the >=4-hop change is 0.82 (<= 12 atoms), 0.95 (13-16) and 1.08 (17-20) of
   the member recipe's, because one tau cannot fit all three. The pooled ratio is 0.97.
5. Confound: 10.8 % of molecules have no rotatable bond and get no torsion noise (M2 sees clean distances for them), while
   nu3 noises every molecule. A `tors` vs `nu3` gap may come from this, not from fragment coherence.
6. `tau` and `sigma` were matched on pair distance change, not on how hard the task is for M2; the audit numbers above
   are the only claim of equal strength.

## Platform notes

First push has no `resume.kernel`. A paused lane resumes after adding `resume.kernel` to both `arm.json` and a new commit
(or `pair.py push --new-push`). Retrieve with `pair.py retrieve`; each lane holds `A/` and `B/`.
Score with `score_noise_coherence.py --retrieved DIR`.
