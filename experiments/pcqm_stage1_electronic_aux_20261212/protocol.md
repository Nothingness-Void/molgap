# Protocol: electronic-structure auxiliary outputs of the front half

Written 2026-12-12, before any oracle or training result was seen. Gates below are not edited afterwards;
changes go into numbered addenda.

## Question
Can the front half (2D graph -> heavy-atom distance distribution, accepted M1) also predict electronic
quantities that the distances do not carry, and does handing those predictions to the back half lower the
official-style dev gap MAE at 500K? Inference stays pure 2D: the new quantities are extra output heads of the
front half. xtb runs only on official training rows (DFT conformers), never on test molecules.

## Roles and limits
Train rows [0, 500000); dev [500000, 550000) for scoring only. `tail_holdout_v1`, official valid and test are
never read. Labels: GFN2-xTB single point (6.8.0, `--gfn 2 --sp --chrg 0 --pop --molden`) on the official
PCQM4Mv2 DFT geometry, derived from the official training set only. Heavy-atom labels are mapped from SDF order
to graph order by matching coordinates to the DFT sidecar (`align.py`); rows that fail are dropped.
No money, no new accounts, no push, <= 50 GB new disk, IMS/Colab need the user's approval first.

## Priors that bound expectations (recorded, not gates)
- C2 (2026-11-23): GFN2-xTB features computed on ETKDG conformers, added after the model: -0.14/-0.19 meV.
  `corr(xtb_gap - yhat, y - yhat)` = 0.04-0.05.
- DFT-distance auxiliary labels (2026-11-23): -3.7 meV at 100K, -0.14 meV at 500K.
- Chemical descriptor/fingerprint auxiliary labels: -2.4 / -1.4 meV (below the 3 meV nomination gate).
- Dev-row seed noise of a back half is about 1.6 meV. So effects below ~2 meV cannot be told from noise on one seed.
Auxiliary gains tend to shrink with data. The decisive test is therefore at 500K, not 100K.

## Stage A: label quality (pilot, rows [0, 10000) and dev)
PASS = >= 99% rows ok, zero NaN, >= 99% of ok rows aligned to the sidecar, `homo_w`/`lumo_w` sum to 1.

## Stage B: zero-training oracle on dev (kill gate, loose)
Frozen C1 + accepted M1 give the dev prediction yhat (91.676 meV MAE, reproduced). Oracle features are the true
xtb labels of the same DFT conformer of each dev molecule, summarised per molecule (scalar orbital energies
and gap, dipole; bond-order statistics; frontier-orbital spread and overlap; charge statistics).
Two-fold cross-fit by molecule, gradient-boosted trees on [yhat, features] -> y; control uses [yhat] only.
Paired molecule bootstrap, 2000 draws.
- The oracle contains conformer-specific information a 2D model cannot know, so it is an upper bound only:
  FAIL closes the direction; PASS does not show the effect is reachable.
- KILL if the all-features oracle improves dev MAE over the control by < 5 meV, or the bootstrap CI is not below 0.
- Group ranking (not gating): each feature group alone vs the control. Only groups with a gain >= 1 meV go to stage C.

## Stage C: end-to-end at 500K (written after stage B; addendum 1)
