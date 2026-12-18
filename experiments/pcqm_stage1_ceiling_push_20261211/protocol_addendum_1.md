# Addendum 1 (2026-12-11, before any submission)

1. `distill` is dropped from wave 1. The full-data M1 teacher was trained on rows [0, 3250000), which includes
   dev [500000, 550000), so a student's dev score would be contaminated. The same applies to the zero-training
   full-M1 numbers: they are in-sample.
2. Its slot trains `base`: the accepted M1 recipe through this experiment's code, seed 42.
3. Screen gate, tightened: an arm PASSES only if it beats BOTH the accepted M1_molmean and the fresh `base`
   by >= 0.0037 A lt8 MAE with both paired CIs entirely below 0. The `base` minus accepted-M1 difference is
   recorded as one sample of single-seed run-to-run noise.
4. Dev is evaluated every 10th pass and the last (monitoring only; nothing is selected on it).
5. Any later full-scale run trains on [0, 500000) plus [550000, 3250000) so that dev stays out of sample.
