# Two M2 pretraining recipe changes at 500K (frozen 2026-12-23, before any result)

The released TGT code (configs/pcqm/tgt_at_200m/pretrain, lib/training_schemes/pcqm) uses distance-loss weight 0.1 and sets no
gradient clip; our M2 uses 1.0 and clips at 1.0. Its losses are scaled differently (per-pair CE over 512 bins, gap L1 on the raw
target), so 0.1 is not an exact match of the ratio.
- Lane lambda01: M2 distance-loss weight 0.1. Lane clip5: M2 gradient clip 5.0. Nothing else differs; no parameter, no extra pass.
Both then train the unchanged C1 (20 passes, seed 42) on the same frozen M1. Control: the stored member m2s44 (same front, same
init seed, 50 passes, T4). K=1 final EMA, dev rows [501000,550000), no tail or official data.

Rules, per lane (score.py): delta vs control > -0.4 meV -> DROP. Otherwise replicate once with front seed 45 and M2 seed 45,
with its own unchanged-recipe control on that front. PASS needs a two-seed mean <= -1.0 meV, both seeds negative and each 95 %
upper bound < 0. One seed never passes (M2 seed spread is about 0.65 meV).

Earlier records: the C1-stage distance weight (0.5 against 0.1) was tested and did not pass its gate; that is the finetune, not
pretraining. No M2-stage weight or clip test was found in the desktop branch or the neural-dist code. The noise-kernel
difference is left out (the noise-shape run suggested cleaner input distances hurt C1).
