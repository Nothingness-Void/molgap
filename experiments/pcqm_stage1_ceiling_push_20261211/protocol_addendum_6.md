# Addendum 6: C1 on the fine front, half+fine (written 2026-12-12 before these runs)

Local result: `fine` (253 classes) passed the addendum 2/3 gate at 500K seed 42: lt8 median -0.0129 A, ge4 -0.0043, valley -0.29 pp, all CI<0.
Frozen C1 was trained on the 64-bin M1 front, so the shipped end-to-end number needs a C1 finetuned on the fine front (same merged 64-bin inputs). The -1.11 meV is "pending" until then.

## E1: C1 on fine front (Kaggle, 2 seeds x 2 chained seeds)
Same recipe as C1 (20 passes, M2_sigma015 init, frozen fine front, merged 64-bin probs). Members seeds 42 and 43 per arm; weights averaged (soup) at the end.
Pass: single-seed K=1 dev gap <= 90.7 meV (<= C1 91.68 - 1.0) and soup <= 89.7 with paired CI<0 vs C1. Report seed spread either way.

## E2: fine seed 43 + base seed 43 (Kaggle one kernel): front-seed variance; front claim stands if fine s43 lt8 median <= base s43 - 0.0037.

## E3: half+fine (local, 500K, 60 passes, seed 42): smaller (3.0M vs 5.9M params) and faster (~0.75x step).
Pass "smaller at equal accuracy": paired bootstrap CI upper bound of (half_fine - M1_molmean) lt8 median MAE <= 0 and valley <= +1.0 pp.
"Smaller, faster and stronger": additionally half_fine <= fine + 0.003. `third_fine` only if half_fine passes. The plain `half` run stays as the width control.
