# Addendum 8 (written 2026-12-13 before the run; Opus ruling; CPU only)
Question: is the within-block gain of the embedding stack (stage D0/D1: -0.83 / -2.25 meV random 2-fold) real, or near-neighbour leakage?
Design: same D0 stack (frozen C1 yhat + 129-dim frozen-M1 embedding, GBM, 2 folds) on dev 50K, but folds are contiguous row blocks: fold = (row // B) % 2.
B = 1000 (primary) and B = 5000. Control = yhat only with the same folds. Stack on C1 (no ensemble predictions exist on dev).
PASS needs all three: gain <= -1.0 meV vs control at B=1000; paired bootstrap 95% CI upper < 0; same sign at B=5000.
Fail -> the within-block gain is leakage, stage D closes for good and the electronic-structure auxiliary line is closed.
Pass -> write the deployment path first (the stacker fits on dev, so dev is spent; tail untouched; official valid read once after final selection).
