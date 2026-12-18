# Addendum 2: local RTX 5060 runs (written before any local training, 2026-12-12)

Evidence motivating arm `fine` (`results/bin_floor.json`, M1 500K, dev, median readout): on SPD1/SPD2 pairs the
MAE (0.036 / 0.033 A) equals what a perfect 64-bin centre predictor scores (0.038 / 0.035 A), so the 8/63 A bin
width, not the model, limits those pairs. No wave-1 arm changes bin width (`l1head` adds a continuous head).

## L1: arm `fine` (screening arm)
- M1 recipe, rows [0, 500000), seed 42, 60 passes, final EMA only. Only change: 253 classes (each of the 63
  uniform bins split in 4, plus the same overflow bin), so merged probabilities give the exact 64-bin layout.
- Gate (same as wave 1): median-readout lt8 MAE <= baseline - 0.0037 A with paired bootstrap 95% CI below 0,
  against M1_molmean and against the wave-1 `base`.
- Report also SPD strata, ge4_lt8, rotatable valley error and frozen C1 on merged probabilities. A gain confined
  to SPD1/SPD2 is a headline-MAE gain, not progress on the conformer-ambiguity ceiling; say so.
- Confound: trained on RTX 5060, controls on T4. A pass earns a Kaggle rerun, not a stage-3 slot.

## L2: data curve (report only, no selection)
- M1 recipe unchanged on rows [0, 100000) and [0, 250000), 60 passes, seed 42, final EMA; compare with the
  500K M1 on the same dev. Fit the log-log slope of median lt8 MAE (and valley error) against train size and
  extrapolate to 3.2M as a rough estimate of what stage 3 buys out of sample. Single seed, fixed pass count.

## Safety
Engine watchdog: TGT_RSS_LIMIT_GB=9, TGT_VRAM_LIMIT_GB=6.5; one run at a time; no data workers.
