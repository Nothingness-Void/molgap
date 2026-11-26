# DeMol-CIN weight decay 100K decision

2026-11-26 JST. `wd005` closes `CLOSED`. `wd010` closes `NEGATIVE_UNDER_CONTRACT` under the [frozen protocol](../protocol.md).

| Arm | Best EMA MAE (meV) | Best pass | Pass-60 EMA MAE (meV) | Give-back (meV) |
|---|---:|---:|---:|---:|
| `wd005` | 134.635 | 35 | 138.426 | 3.791004 |
| `wd010` | 134.315 | 43 | 137.719 | 3.404185 |

The frozen comparison is `wd010` minus `wd005`. The aligned pass-60 estimate is **-0.707 meV**, paired 95% interval **[-1.722, 0.289] meV** over the same 50,000 internal development rows. The main EMA checkpoint rescores matched the remote pass-60 trace within the scorer's 0.0001 eV validation tolerance. Give-back uses the unrounded native trace. The training trace has 60 passes, 46,860 updates and 5,998,080 presentations per arm. The measured allocation ledger records 10.558 T4-device-hours across both arms, including allocated idle time. Queue time was unmeasured.

The pass-60 gain and give-back miss the predeclared nomination gates.

[Endpoint rescoring, file pins and paired results](pass60_analysis.json) · [Attribution](attribution.md) · [Standard selected-endpoint summary](measured_pcqm-demol-wd-endpoint-100k-20261125-s42.json)
