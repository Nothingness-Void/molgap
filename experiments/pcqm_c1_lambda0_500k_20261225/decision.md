# Decision: C1 denoise weight 0 on the polar-H chain (500K)

**KEEP_0.1** (line of `protocol.md`: the mean is not below 0). 2026-12-25. Numbers in `result.json`.

| Dev rows [501000, 550000), K=1, weight 0 minus 0.1 | Weight 0 | Weight 0.1 | Delta meV | 95 % interval |
|---|---:|---:|---:|---|
| both seeds (decides) | | | +0.03 | [-0.29, +0.39] |
| seed 45 | 89.71 | 89.46 | +0.25 | [-0.18, +0.71] |
| seed 46 | 89.56 | 89.74 | -0.18 | [-0.58, +0.22] |

**Reading.** The two seeds point in opposite directions and both intervals reach 0. Going from 0.5 to 0.1 already took
what this weight had to give (-0.48 meV over four seeds); removing the last 0.1 neither helps nor clearly hurts. This
does not show that 0 and 0.1 are equal: differences under about 0.4 meV are not resolved. Do not tune this weight further.

**Scope.** Polar-H 500K chain, two seeds, no seed noise in the interval; dev rows were read many times.

**Run note.** Seed 45 was trained twice. The first run finished 20 passes, then a power cut three minutes later left its
weight files unreadable (zero-filled); they were never scored. The rerun started from scratch and is the scored one. The
damaged folder is kept beside it: `D:/molgap-artifacts/c1-lambda0-20261225/polar-s45-damaged-by-power-loss`.

## Timing against the run before the infrastructure rework (12-23, same recipe and card)

| Step | 12-23 | 12-25 |
|---|---|---|
| start of work to job queued | about 8 min (to job start) | 1 min 33 s |
| waiting in the queue | none | about 2 h: too much RAM declared, and the scheduler counted reserved memory (both fixed) |
| training, 45 / 46 | 58 / 57 min | 58 / 60 min |
| training end to committed decision | about 6 min | about 3 min |
