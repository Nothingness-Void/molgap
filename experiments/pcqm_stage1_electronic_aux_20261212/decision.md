# Electronic-structure auxiliary outputs of the front half: closed at the zero-training gate

2026-12-12, local CPU/GPU, no training, no remote job, no tail/valid/test. Verdict: **NEGATIVE_UNDER_CONTRACT** for
"front half predicts xtb electronic summaries and hands them to the back half".

- Labels are sound: GFN2-xTB on official DFT conformers, 100% success on 60K rows, mapped to graph order by coordinate
  matching (SDF order differs from graph order), elements verified 5000/5000.
- Stage B (true labels of the DFT conformer, upper bound): -13.8 meV [-14.4,-13.3] vs control; scalars -7.7.
- Stage B2 (realizable: frozen-M1 embeddings -> probe -> stack on frozen C1): -0.04 meV [-0.25,+0.16]; gate was
  <= -1.5 meV with CI below 0. FAIL. The frozen C1 prediction already reads xtb gap better (R^2 0.87) than the M1
  embedding (0.81): the information is already in the back half.
- Not tested: an auxiliary-loss-trained front half (representation effect). Priors (distance aux -0.14 meV at 500K,
  chemical aux -1.4..-2.4, C2 -0.14) put it inside the 1.6 meV seed noise, so it was not started.
- Cross-fitting question is moot for this route; if a later route needs xtb heads, they would need out-of-fold
  outputs like the distance heads.

## Addendum 5 verdict (2026-12-12 21:25): auxiliary-loss front, NEGATIVE
Retraining the front half with the xtb auxiliary heads (node charge/HOMO/LUMO shares, bond order, 8 molecule scalars; weight 1.0; 250K rows; 60 passes)
did not improve the distance prediction: lt8 median MAE 0.19253 vs control 0.19227 Å, diff +0.00026 [-0.00021, +0.00075]. Gate (<= -2% with CI < 0) failed.
The back-half matched test is not run. Together with stage B2/D0-D2 this closes "electronic information as extra supervision or extra input for the front half" on the 250K screen,
at one seed and one weight. It does not exclude a gain at larger scale; the prior from DFT-distance (-3.7 meV at 100K, -0.14 meV at 500K) and descriptor (-1.4 to -2.4 meV) auxiliary labels predicted a null at this size.
