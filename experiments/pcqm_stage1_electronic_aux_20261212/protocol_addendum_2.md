# Addendum 2 (written 2026-12-12 afternoon, before the run): does the front half hold residual information the back half misses?

Motivation. The route "predict xtb outputs" is closed (decision.md). The user's wider theme is "give the back half
more front-half information". The accepted back half (C1) sees only expected-RBF, entropy and std of the 64-bin
distance distribution; the 129 pooled pair-stream numbers of the frozen M1 are not passed to it.

Test D0 (zero training, CPU only, dev 50K, frozen M1 and frozen C1, no xtb): 2-fold cross-fit by molecule, the same GBM
as stage B2. Stack [yhat] + M1 embedding (129) -> y, versus control [yhat] only. Report also against raw C1 (91.676).
GATE: improvement over control >= 1.5 meV with paired 95% CI entirely below 0 -> the interface is worth a training
test (back half retrained with a richer front-half input, cross-fitted). Otherwise this interface idea is closed.
Caveat: a 25K-row GBM stacker is a weak reader of 129 dense numbers, so FAIL is also weak evidence; a PASS is strong.
