# Decision (2026-12-22): PASS by protocol.md

253-bin front minus 64-bin front, same back seed, dev rows [501000,550000), K=1. Numbers: result.json.
New seeds (decide): 44 -1.395 [-2.046, -0.636], 45 -1.249 [-1.982, -0.502]; mean -1.322 [-1.951, -0.635].
Seen seeds (listed apart): 42 -1.270, 43 -1.092. All four intervals are below zero.

Meaning: the gain is stable across back-end seeds. Limits: all pairs share one front per bin width, so front-seed variation is
not measured here (fine-front35 and the Colab pair address it); 500K only; the two new controls ran on RTX 5060 while the
253-bin arms ran on T4; size at 3.25M rows is unknown. No model-recommendation change.

Added at closure (2026-12-23), verdict unchanged: both runs named above as open have since finished with `ABANDON` under
their own rules (seed-43 front pair at 60 passes: +0.097 meV; two front seeds at 35 passes: +0.407 meV). This PASS covers
one front pair only and did not repeat on other fronts; it is not a reason to adopt 253 bins.
