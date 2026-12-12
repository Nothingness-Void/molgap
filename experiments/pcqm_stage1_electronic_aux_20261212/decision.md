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

## Addendum 6 verdict (2026-12-12 21:45): conformer-ensemble xtb gap, NEGATIVE (information bound)
6000 dev molecules (5973 usable), ETKDGv3+MMFF 10 conformers, GFN2 gap per conformer. 5-fold molecule cross-fit linear readout on frozen C1:
control 79.50 meV; + ensemble mean gap +0.007 [-0.029, +0.043]; + all ensemble features +0.015 [-0.072, +0.107]; DFT-conformer xtb gap -0.18 [-0.36, -0.004]. Gate (>= 1.5 meV) failed.
The 2D-reachable part of the xtb gap is already in C1's input. What still correlates with C1's residual lives in the specific DFT conformer (partial corr 0.136 vs 0.055), which no 2D front can supply
without better distances. Closes the whole "electronic summaries as extra information for the back half" route; the only open lever is the distance quality itself.

## Addendum 7 verdict (2026-12-13): geometric conjugation features of the true conformer, NEGATIVE
Torsion of conjugated single bonds, conjugated-cluster planarity/size, bond-length alternation, shape. Oracle on the TRUE DFT conformer (dev 50K, 2-fold GBM, control [yhat]=93.46 meV):
geometry -1.27 [-1.48,-1.08]; geometry without shape -1.90 [-2.09,-1.71]; shape only +0.50; xtb scalar group -7.70; both -9.47. Gate (>= 3 meV) failed; G2 not run.
Even a perfect geometry-physics head would add under 2 meV. The residual that the true conformer explains is mostly electronic (xtb gap/frontier energies), which stage B2 showed is not predictable from 2D beyond what C1 has.

## Addendum 8 verdict (2026-12-13): block-grouped embedding stack, NEGATIVE
Contiguous-block folds (B=1000 / 5000 rows): +0.62 [-0.08,+1.28] / +1.35 [+0.78,+1.89] meV vs control. The earlier within-block gain was near-neighbour leakage. Stage D closed. The electronic-structure auxiliary line is closed.
Opus gate ruling: retraining screens need a gate at k x the standard error of the seed-pair difference (~2.3 meV at one seed per arm, so 3 meV is a ~1.3 sigma floor, not strict); frozen-stack probes need paired CI upper < 0 and >= 0.5-1 meV on the best ensemble prediction. No closed route reopens under any such rule.
