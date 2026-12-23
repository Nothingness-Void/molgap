# Decision: 253-bin fronts at 35 passes (500K, Kaggle dual T4)

Verdict under the frozen rule in `protocol.md` (with its pre-result amendment to two fronts): **`ABANDON`**. Scored once,
2026-12-23, `result.json`; valid. Dev rows [501000,550000), 49,000 molecules, K=1 final EMA, paired block bootstrap. No tail,
official valid or test row was read.

253-bin minus 64-bin at 35 front passes: **+0.407 meV [-0.008, +0.843]** (the 253-bin fronts are not better; threshold for
ABANDON is above -0.4).

| Front seed | M2 seed | 253-bin | 64-bin (stored) | delta |
|---|---|---:|---:|---:|
| 42 | 43 | 92.217 | 91.572 | +0.645 |
| 42 | 44 | 91.822 | 91.356 | +0.466 |
| 43 | 43 | 91.897 | 91.417 | +0.480 |
| 43 | 44 | 91.653 | 91.618 | +0.035 |

Per front: +0.555 and +0.258 (neither negative). Report only: K=8 +0.506 [+0.081, +0.962]; against the accepted 60-pass 64-bin
front on the same M2 -0.039 [-0.849, +0.696].

Run: kernel `nothingnessvoid/molgap-fine-front35-slot1-500k` v1, both lanes finished, 8.4 h wall. The second kernel
(`nvoid912`, fronts 44 and 45) was cancelled by the user before any result; it is not a failure and its partial outputs were
not retrieved or scored. Its cost is not measured.

Limits: two independent fronts; stored controls from the day before; 500K rows only. This does not test 253 bins at 60 passes.
