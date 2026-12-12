# Addendum 1 (written 2026-12-12 before the realizable-oracle run; after stage B)

Stage B passed the kill gate (-13.8 meV) but used true xtb labels of the DFT conformer, which a 2D model cannot
know. C2 (xtb on ETKDG conformers) gained only 0.14-0.19 meV. So stage B is not evidence that the effect is reachable.

## Stage B2: realizable oracle (zero training, dev only)
Probe inputs: 129 pair-stream summaries of the frozen accepted M1 (out-of-sample on dev; M1 never saw dev rows
and was not trained on xtb labels, so this under-states what auxiliary training could reach).
Targets: the 24 molecule-level xtb summaries of `feat.py`. Probe: gradient-boosted trees, 2-fold by molecule
(fold A fits -> predicts fold B, and back). Reported: R^2 per target, and R^2 of the same probe from [yhat, n_atoms]
alone (so new information shows as the difference).
Stacker: exactly the stage B cross-fit (2 folds, other random split), inputs [yhat] + probe predictions.
Compared with the stage B control ([yhat] only) and with the raw C1 (91.676 meV); both columns reported.

GATE for entering stage C training: all-features probe stack improves dev MAE over the control by >= 1.5 meV
with paired molecule-bootstrap 95% CI entirely below 0. Otherwise the route "hand predicted electronic outputs
to the back half" is closed on this evidence, and no training is started. (Training an auxiliary-loss front half
could still add information through better representations; the priors say that is near the noise floor, so
it is not started without this gate.)
