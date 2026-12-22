# Decision (2026-12-23): ABANDON

Ran as the Kaggle pair `nvoid912/molgap-finebin-front43-500k` (dual T4, commit `b38abe8c1`), not on Colab; both arms 20 of 20
passes on the same GPU model and torch version. Numbers: `result.json`. Dev [501000,550000), 49,000 molecules, K=1 final EMA,
253 bins minus 64 bins behind the seed-43 front: **91.580 vs 91.483 meV, +0.097 [-0.954, +1.013]**. K=8 mean: +0.323
[-0.569, +1.130]. Rule: delta > -0.4 -> ABANDON.

Correction at closure: the first write of this file gave 91.319 vs 91.178 and +0.14 [-0.87, +1.03]; those were computed on all
50,000 rows [500000,550000), not the protocol's rows. The verdict is the same either way.

The front-seed-42 pair (-1.27 meV, four back seeds) did not repeat behind this front pair. One front pair and one back seed, and
the interval reaches past -0.8: the cause of the difference is not known.

Notes: the branch has no scorer file; `result.json` was computed from the protocol's rule with
`molgap.router.block_bootstrap_widest` defaults. The prospective record's action id and planned cost say Colab (it ran on
Kaggle). The kernel verified the 253-bin front file by digest; the 64-bin front's weight hash equals that of the local CPU check
run that used the pinned file.
