# M2 pretraining schedule at 500K (frozen 2026-12-22, before any result)

Question: can the back end's pretraining use its passes better, with no new parameter?
- Lane warm: M2 (init seed 44) first receives the weights of the frozen front M1 (backbone and head; only dist_in is new),
  then the unchanged 50-pass recipe. Same parameters, same training time.
- Lane long: M2 from scratch, 75 passes instead of 50 (+2.3 h of T4).
Both then train the unchanged C1 (20 passes, seed 42) on the same frozen M1. Control: the stored member m2s44 (same front,
same init seed, 50 passes, T4). K=1 final EMA, dev rows [501000,550000), no tail or official data.

Rules, per lane (score.py): delta vs control > -0.4 meV -> DROP. Otherwise replicate once with front seed 45 and M2 seed 45.
PASS needs a two-seed mean <= -1.0 meV, both seeds negative and each 95 % upper bound < 0. One seed never passes
(M2 seed spread is about 0.65 meV). Limits: one frozen front; a 500K null does not rule out longer pretraining at 3.25M rows,
and a 500K pass does not show the full-scale size.

Not covered by these earlier closed items: C1 40 vs 20 passes (finetuning, not pretraining); the front's pass counts.
No earlier M1 -> M2 warm start was found in the desktop branch, the archive branches or the neural-dist code.

Clarification before any result (review): a replication needs its own 50-pass from-scratch control on the same front 45 and
M2 seed; the stored m2s45 used the old front and is not that control. In lane warm the M2 init seed has almost no effect.
If the kernel pauses: add resume.kernel to both arm.json files, commit, then push; retrieve version 1 first and merge.
