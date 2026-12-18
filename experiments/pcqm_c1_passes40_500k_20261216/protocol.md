# C1 back end: 40 passes against 20 (500K)

Frozen before any result. Question: does training the frozen-front C1 back end twice as long lower the dev gap error?
Rank 5 of the 12-14 local 500K program. Its own start condition (underfit) was not shown (train/dev gap 23.8 meV at 20
passes); it runs because the user asked to use the idle second Kaggle slot. Prior expected gain 0 to -2 meV.

Runs: per seed (42 kaggle2, 43 kaggle3) and per front (accepted heavy-atom M1/M2; polar-H M1/M2 from
polar-h-proof-20261215), 40 passes then 20 passes on the same card. Only passes and batch-order seed differ.

Endpoint: per-molecule |error| difference 40 minus 20, final EMA, K=1, pure 2D, no checkpoint picked, on dev rows
[501000, 550000), widest block bootstrap (molgap.router.block_bootstrap_widest). Per front: PASS if both seeds are
negative, each CI upper < 0 and the two-seed mean <= -1.0 meV; otherwise NOT PASS. Longer C1 is adopted only if both
fronts PASS. A lane that did not finish both lengths is INCOMPLETE (resume, do not judge). Seed here does not move the
backbone init (that comes from M2), so the two seeds do not sample init noise. Tail holdout, official valid and test
are not read.
