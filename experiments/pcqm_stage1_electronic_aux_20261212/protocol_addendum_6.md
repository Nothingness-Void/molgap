# Addendum 6 (written 2026-12-12 21:10, before the run; CPU only, no training, diagnostic bound)

Question. Stage B2 asked whether a front half could predict xtb summaries; the practical ceiling of that idea is
E[xtb summary | 2D graph], the conformer-averaged value. Test the ceiling directly with a conformer ensemble made
from the 2D graph (RDKit ETKDGv3 + MMFF94s, 10 conformers, GFN2 single point on each). This is a diagnostic of
information content only: it builds 3D, so it can never be an inference path.

Data. 6000 dev molecules (rows [500000, 506000), SMILES from the official OGB CSV, atom order = graph order),
frozen-C1 prediction yhat and label y from `c1_dev.npz`, DFT-conformer xtb summaries from stage B (same rows).
Features per molecule from the ensemble: mean, median, min, max, std of the xtb gap; mean HOMO, LUMO energies.
Reference feature: the xtb gap of the actual DFT conformer (the stage B oracle).

Readout (linear, 5-fold cross-fit by molecule, same folds for all columns; molecules split by row index mod 5):
MAE of  y ~ yhat  (control)  versus  y ~ yhat + ensemble features; paired molecule bootstrap, 2000 draws.
Also the partial correlation of each feature with the residual y - yhat after removing yhat.
GATE (information exists and is 2D-reachable): ensemble features improve MAE over control by >= 1.5 meV with the CI
below 0. Otherwise the conformer-averaged electronic summaries add nothing beyond C1, which closes auxiliary
xtb supervision as a source of new information (it can still act as a regulariser; that is the stage C1 front test).
Failures of ETKDG/xtb on a molecule drop that molecule from all columns (count reported).
