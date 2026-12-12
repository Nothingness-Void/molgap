# Addendum 4 (written 2026-12-12 afternoon, before the run)

D1 failed its dev gate (fit on rows 550K-750K, score on dev: +1.27 meV worse than control) because C1's error differs
by row block (dev 91.7; rows 550K-750K 97.7-110.8), so a stacker fitted on one block does not transfer to another.
A post-hoc 2-fold cross-fit inside the 200K rows showed -2.25 meV [-2.40,-2.10] vs raw C1. That cannot separate
"front-half information" from "recalibration to the block". Test D2 (zero training, CPU):
fit on shards 11+12 (rows 550K-650K), score on the other block 13+14 (700K-750K is shard 14; 650K-700K is shard 13),
and the reverse; control = [yhat] only fitted on the same rows. Report gain vs control and vs raw C1, paired bootstrap.
Reading rule: a gain vs control >= 1.5 meV with CI < 0 on the held-out block means the extra front-half numbers carry
information that transfers across blocks (a recalibration would not give a gain over the [yhat]-only control, which
already recalibrates yhat). Exploratory (post-hoc design), so it can motivate a trained test but not adopt anything.
