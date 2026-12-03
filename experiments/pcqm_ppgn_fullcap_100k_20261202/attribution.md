# Attribution note: 100K scale-up STOP is not supported by the curves

Status: agent interpretation (weak evidence). `decision.md` is unchanged and remains the closure record.
Approved by the user on 2026-12-03 to restate the verdict as "100K data-limited, scale-up untested".

## Supported by the retained logs
- Paired effect at pass 60: -15.60 meV (95% CI -16.80 to -14.45) vs separable; the CI excludes zero.
- Absolute dev MAE trails the aligned GPT-T reference by 26.5 meV and the 50/50 blend worsens, so no absolute claim is made here.
- Dev MAE was still falling in passes 40-60. Per-10-pass dev drop for the matmul/dual arm shrinks toward zero only near pass 60.

## Compatible, not identified
- Schedule: cosine learning rate reaches 0 at pass 60, so a late plateau fits both "data saturation" and "learning rate exhausted".
- Late train/dev gap (train falls while dev stalls) fits overfitting at 100K rows.

## Not supported
- "The architecture cannot scale" and "no headroom": no 500K or learning-rate-hold run exists.

## Cheapest discriminator
A paired 500K run with a learning-rate-hold branch. Prepared on branch `codex/exp/ppgn-sswl-500k-20261203`; not submitted at the time of writing.

Dev rows 500,000-549,999 only. No tail_holdout_v1, official valid or test row was read.

## Superseded by the 500K evidence (2026-12-03)

The cheapest discriminator named below was run. At 500K the matmul-vs-separable effect is +0.152 meV (95% CI -0.569 to +0.848), so the 100K gain of -15.6 meV is not detectable. The learning-rate-hold branch is 11.9 meV worse than annealing (154.64 vs 166.49 meV), so the gain came from annealing. Verdict: STOP (NEGATIVE_UNDER_CONTRACT), failure mode lost_at_scale.
Read this 100K note as history. The 500K `decision.md` and its `attribution.md` own the current reading.
Dev rows 500,000-549,999 only. No tail_holdout_v1, official valid or test row was read.
