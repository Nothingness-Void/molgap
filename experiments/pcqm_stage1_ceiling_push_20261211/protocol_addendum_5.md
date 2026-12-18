# Addendum 5: smaller front, C1 seed soup (written 2026-12-12 before any of these runs)

User goals added 12-12: (1) smaller, faster, stronger models; (3) back half better at the same parameters, front + back total fixed.
Evidence: ceiling measurement (PROGRESS.md) puts the front within ~13% of its distance floor; a 17-model average of 500K gap models
reaches 87.76 meV against 91.68 for C1, so model variance, not capacity, is the open room at 500K.

## S1: smaller front (local RTX 5060, 500K, 60 passes, seed 42, final EMA)
Archs `half` (3.00M params, 8 layers x 216) and `third` (1.91M, 6 layers x 200); step time 0.75x / 0.57x of base on the shared card.
Pass ("smaller and faster at equal accuracy"): paired bootstrap 95% CI upper bound of (candidate - M1_molmean) on median-readout lt8 MAE <= +0.005 A
and on rotatable SPD3 valley error <= +1.0 pp. Pass = the cheaper model replaces M1 in later stages; fail = report the loss.

## S2: C1 seed soup (Kaggle, same parameters, no inference cost)
C1 finetunes (accepted Expected-RBF recipe, frozen M1_molmean, M2_sigma015 init, 20 passes) with seeds 43..46; members: s42 (existing) + new seeds.
Weight-average the final EMA weights of all members (soup); report also the mean of member predictions as the reference ensemble.
Pass: soup K=1 dev gap MAE <= C1 - 1.0 meV (<= 90.68) with paired molecule-bootstrap 95% CI below 0 against C1 s42,
and not worse than the best single member. Fail otherwise; the ensemble number is reported either way.

## Rules
Final EMA only; dev numbers per pass are monitoring. Opus review before each Kaggle submission. A local pass earns a Kaggle rerun, not a stage-3 slot.
