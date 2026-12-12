# Addendum 7 (written 2026-12-13, before any run; CPU only, zero training)

Question. The xtb summaries were a poor choice of "physics": C1 already holds their 2D-reachable part. Which *geometric* physics of the
true DFT conformer (conjugation planarity: torsion of conjugated single bonds, planarity of the conjugated cluster, bond-length alternation,
molecular shape) explains the frozen-C1 dev residual, and can the frozen front's embedding predict it?

Features (per molecule, from DFT heavy-atom coordinates in graph order; "conjugated" = xtb Wiberg order >= 1.25 for a double-bond-like bond;
a rotatable conjugation bond = a single bond (WBO in [0.9, 1.25)) whose two atoms both touch a conjugated bond):
 n_rot_conj, mean/min of cos^2(torsion) over those bonds, sum(1-cos^2), fraction with cos^2 < 0.5;
 size of the largest conjugated cluster (atoms joined by WBO >= 1.25 or by rotatable-conjugation bonds), its plane RMS, its radius of gyration,
 mean bond length of conjugated single bonds, mean bond-length alternation along the cluster;
 whole-molecule shape: three normalized inertia eigenvalues (asphericity), radius of gyration, n_heavy.
Note: WBO from the DFT conformer is used only to classify bonds (an oracle shortcut); the geometry numbers are real.

Stage G1 (oracle): same 2-fold GBM cross-fit as stage B (control = [yhat], dev 50K, paired bootstrap 2000).
  Columns: geometry features, and (reference) xtb scalar group. GATE G1: geometry features improve MAE >= 3 meV with CI < 0.
  Else geometry physics adds nothing beyond C1 and the route closes here.
Stage G2 (realizable, only if G1 passes): probe the geometry features from the frozen-M1 embedding + [yhat, n_atoms] (2-fold),
  stack on frozen C1. GATE G2: >= 1.5 meV with CI < 0 versus control; also report probe R2 per feature. Cross-block transfer check (the
  stage D lesson) is required before any claim: fit on dev half A rows by index block, score on the other block.
Pass of G2 -> a targeted front-half head for the best features and a matched C1 test (new addendum). Fail -> close the physics-features route.
