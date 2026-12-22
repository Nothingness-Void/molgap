# Decision: M2 pretraining noise coherence (500K, Kaggle dual T4)

Verdict under the frozen rule in `protocol.md`: **`INVALID` for both lanes**, recorded as `INCONCLUSIVE` / `STOP`. Scored once,
2026-12-22, `result.json`. Dev rows [501000, 550000), K=1 final EMA. No tail, official valid or test row was read.

| Lane | M2 clean-distance MAE (band 55 to 60) | C1 dev MAE | minus m2s44 (same init) |
|---|---:|---:|---:|
| nu3 | 53.71 | 92.021 | +0.121 [-0.636, +0.840] |
| tors | 50.00 | 93.197 | +1.297 [+0.152, +2.428] |

Why invalid: both back ends fall below the band. They read clean distances better than the members do (about 57), so
the band, meant to catch failed pretraining, tripped on the good side. The rule is not changed after the fact.

Descriptive: both lanes finished every pass, and the front was unchanged. Neither lane is near the pass line (91.40), and `tors` is worse than
the paired control. Without the band, both would read KILL (no gain against m2s44, or worse). tors minus nu3 is +1.176 [0.218, 2.069]: no lead for
fragment-shaped noise. Better clean-distance reading did not carry to predicted distances.

Limits: one init seed per lane; the two noises are matched on pair-distance change, not on difficulty; about 11% of molecules get no
torsion noise. No rerun is planned: a rerun with a wider band would only repeat these numbers.
