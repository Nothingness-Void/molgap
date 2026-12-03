# Attribution note: 100K scale-up STOP is not supported by the curves

Status: agent interpretation (weak evidence). `decision.md` is unchanged and remains the closure record.
Approved by the user on 2026-12-03 to restate the verdict as "100K data-limited, scale-up untested".

## Supported by the retained logs
- Paired effect at pass 60: -5.81 meV (95% CI -6.97 to -4.65) vs single-axis; the CI excludes zero.
- Absolute dev MAE trails the aligned GPT-T reference by 33.6 meV and the 50/50 blend worsens, so no absolute claim is made here.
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

The cheapest discriminator named below was run. At 500K dual beats single by 3.337 meV (95% CI -3.938 to -2.739; dev MAE 115.335 vs 118.671 meV). The learning-rate-hold test is mixed (hold branch 118.702 meV). Verdict: INCONCLUSIVE; a second seed needs a person's authorization.
Read this 100K note as history. The 500K `decision.md` and its `attribution.md` own the current reading.
Dev rows 500,000-549,999 only. No tail_holdout_v1, official valid or test row was read.
