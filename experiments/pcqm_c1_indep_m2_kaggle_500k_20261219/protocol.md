# C1 members from independent M2 starts, same platform (500K, Kaggle T4)

Frozen before any result. Status: PREPARED 2026-12-19. Nothing trained.
No tail row (3,250,000 and above), official valid or test row is read. Inference is pure 2D.

## Question

The local run `pcqm_c1_indep_m2_500k_20261216` (RTX 5060, one new M2) gave -1.51 meV for a C1 member from an
independent M2 against same-M2 members. Its controls came from Kaggle T4 and its candidate from a local GPU, and only
one M2 was tried. Does the gain hold when every member trains on the same platform, with four M2 starts?

## Runs

One C1 back end = frozen accepted M1 front (`m1_heavy.pt`, sha256 `cf926dfe...bf1d`, 60 passes) + a lane's own M2.
Four lanes, each on one T4: stage A trains M2_sigma015 (50 passes) with backbone init seed S; stage B trains C1
(20 passes) with batch-order seed 42; stage C trains C1 (20 passes) with batch-order seed 43.

| Kernel | GPU 0 | GPU 1 |
|---|---|---|
| `nothingnessvoid/molgap-c1-indep-m2-slot1-500k` | `m2s42` (S=42) | `m2s43` (S=43) |
| `nothingnessvoid/molgap-c1-indep-m2-slot2-500k` | `m2s44` (S=44) | `m2s45` (S=45) |

Plan: 4.60 + 2.57 + 2.57 = 9.74 h per lane, wall cap 10.5 h. S=42 is the accepted init. Only S and the C1 seed differ.
Data: rows [0, 500000) train, dev rows [500000, 550000), scored on [501000, 550000) (1000-row gap).
Check before the push: init 42 equals the accepted init, 43/44/45 differ from it and from each other; the C1 stage
ran one real pass locally (dev K=1 MAE 95.0 meV after pass 1, M1 unchanged).

## Gate (dev [501000, 550000), K=1 final EMA, no checkpoint picked, `molgap.router.block_bootstrap_widest`)

A pair is the mean of two members' predictions. Cross pairs: the six pairs of M2 starts, both with C1 seed 42.
Control pairs: the four M2 starts, each with its own C1 seed 42 and seed 43 members.

- Valid: all eight C1 members finished 20 passes, and each single-member MAE is within 1.5 meV of the mean of the
  eight. Otherwise INVALID (not a negative); a lane not finished is INCOMPLETE (resume, do not judge).
- G1: mean |error| of the six cross pairs minus the mean of the four control pairs <= -1.0 meV, the 95% CI upper end
  of that per-molecule difference < 0, and each of the six cross pairs is better than the control mean.
- G2: mean residual correlation of the six cross pairs <= the mean of the four control pairs - 0.015.
- PASS needs Valid, G1 and G2. A valid run that fails closes the line as not worth a separate M2 per member.
- Report only: the four-member ensemble of one C1 seed-42 member per M2 start against the closed shared-M2
  four-member ensemble, and the E4 increment of each.

## Limits

1. The control pairs differ in batch order and the cross pairs in M2 start (both C1 seed 42 for cross pairs), so the
   gap measures the start, not luck of order.
2. GPU kernels are not deterministic: part of any gap is not the init seed. Four starts, not one, bound this.
3. All lanes share one front. A gain says nothing about independent fronts.
4. The C1 stage sets its backbone builder to init 42 before loading the M1 and M2 weights (`models.bare_backbone()`
   needs a recipe since commit 3d2333038); the loaded weights replace that init.

## Platform notes

Pairs use 2 x 10.5 h of the 21.41 h left on kaggle1 at the start. A paused lane resumes with `pair.py push --new-push`
after the 09:00 JST quota refresh. Retrieve with `pair.py retrieve`; each lane holds `A/`, `B/`, `C/` with
`C1_exrbf_frozen/dev_predictions.npz`.
