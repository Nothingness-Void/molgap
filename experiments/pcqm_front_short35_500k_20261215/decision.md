# Decision: 35-pass front at 500K (2026-12-16)

Run: local RTX 5060, job `1215-180837-front-short35`, completed. Numbers: `D:/molgap-artifacts/front-short35-20261215/result.json`.
Per-molecule absolute gap error differences in meV, widest row-block 95% interval, negative is better.

| Comparison | dev | sel |
|---|---|---|
| 35-pass heavy chain minus 60-pass baseline | -0.46 [-1.15, +0.26] | -1.17 [-2.45, +0.06] |
| polar-H chain minus 35-pass heavy chain | -1.80 [-3.56, -0.32] | -2.62 [-3.68, -1.51] |
| polar-H chain minus 60-pass baseline | -2.26 [-4.23, -0.53] | -3.79 [-5.33, -2.54] |

35-pass heavy chain: dev 91.21 meV, sel 108.38 meV.

## Verdict by the frozen rules

1. Schedule non-inferior: **yes** (both upper ends below +1.0 meV). 35 front passes may be used instead of 60.
2. Accuracy gain from the shorter front: **no**.
3. Polar H supported: **yes** (upper end below 0 on both blocks). The shorter front recovers 21% (dev) and 31% (sel)
   of the polar-H chain's gain.
4. The "no independent evidence" condition is not met.

## Limits

One run per chain. "Supported" is not "replicated": the two chains start from different pretrained back inits (trained
on different machines), and noise between independently pretrained chains was never measured. The dev upper end
(-0.32) is thin. The claim is about the polar-H chain, not about H nodes in one stage.

## Next

`pcqm_polar_h_replicate_500k_20261216` retrains both chains on one Kaggle kernel.
