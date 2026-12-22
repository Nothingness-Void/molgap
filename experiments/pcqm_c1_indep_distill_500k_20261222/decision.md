# Decision (2026-12-23): DROP both arms

Kaggle nvoid912/molgap-c1-distill-500k (dual T4, commit 617b8fc0a), dev [501000,550000), K=1 final EMA, control 91.972 meV.
- half: 91.820 meV, delta -0.15, 95 % [-0.54, +0.22] -> DROP
- full: 92.202 meV, delta +0.23, 95 % [-0.50, +0.91] -> DROP
Step 0 had shown a 3-teacher ensemble gain of 2.64 meV on training rows; the single student did not take it up in this recipe.
This speaks for this teacher set, these two weights and the 500K C1 stage only.

Records: the step-1 record (`rml_step1/`) is closed with this verdict. The step-0 record (`rml/`, forward-only diagnostic:
teacher dev predictions reproduce within 0.03 meV, rechecked at closure; in-fit lane kept) stays open: it read labels of
500,000 training rows outside [0,500K) (shards 13..58) for which no row-manifest role identity is registered.
