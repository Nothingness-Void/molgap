# Short front at 500K (frozen before launch, 2026-12-15)

**Question.** Does training the two-stage front for 35 passes (full cosine over 35) instead of 60 keep or improve the
gap error of the frozen-front back half, and does the polar-H result survive once the front length is matched?

**Deficiency.** Front dev cross-entropy is lowest near pass 30 (1.026) and reaches 1.085 at pass 60.

**Change.** Front `--passes 35`. Back half unchanged (20 passes, frozen front, same M2_sigma015 init, seed 42).
One arm, one seed. This tests the 35-pass schedule; it does not isolate overfitting from the faster rate decay.

**Alternatives.** Schedule effect, not polar H, explains the polar-H gain; seed noise (earlier init spread about
1.6 meV, from memory, not re-checked); polar H adds information regardless of length.

**Related closed lines.** `reg` front arm (doubled dropout and drop-path): no gain. Calibration fixes: failed.

**References.** 60-pass baseline `acc1-ensemble-20261212/preds/c1@m1_molmean/{dev,sel}.npz`
(sha256 dev `6091a689d3d5a73bcb2608b03c33408b11cf3b3c36605a7a058bde151cb42934`,
sel `49a6dde59b0621c00bf1cbaf3f711673ff03e425a663178668297a451288989c`);
polar-H run `polar-h-proof-20261215/run_500k_e2e/C1_polarH_exrbf` (35-pass front, seed 42).

**Rows.** Train [0, 500000). dev [500000, 550000): used many times. sel [600000, 650000): used for ensemble member
selection and the polar-H report. No further selection is made on sel after this verdict. Tail holdout and official
splits are not read.

**Rules** (delta = per-molecule absolute error, 1000/2000/5000 row-block bootstrap, widest; negative is better):

1. Schedule accepted as non-inferior if the CI upper bound of short35 minus baseline60 is below +1.0 meV on both blocks.
2. Accuracy gain claimed only if, on both blocks, the CI upper bound is below 0 and the point estimate is at most -2 meV.
3. Polar H supported only if the CI upper bound of polar minus short35 is below 0 on both blocks.
4. If short35 recovers at least 70% of the polar gain on both blocks and polar minus short35 includes 0, polar H has
   no independent evidence and gets no further arm.

No early stop and no snapshot choice from training curves. Speed reading: front wall time against 60 passes.

**Cost (estimate).** About 3.3 h on the local RTX 5060, queued with `platforms/local/gpu_lock.py`.

## Addendum, 2026-12-15 14:40 JST (before the front finished its first pass; no result seen)

- Back-half seed spread with a fixed front (4 stored C1 seeds on the fine front): dev 90.42-90.84 (range 0.42), sel
  107.99-108.59 (range 0.60, recomputed on CPU). Both are below 2 meV, so rule 2 is unchanged. Retraining the front
  adds further spread that these numbers do not contain.
- The two same-recipe baselines quoted elsewhere (0.02 / 0.86 meV apart) share one back half; they measure the front only.
- Rules 3 and 4 compare whole chains, not the H nodes alone: the polar-H back half also started from a different
  checkpoint (pretrained on 3D data with H), and the 60-pass baseline was trained on Kaggle while the 35-pass and
  polar-H runs are local. Any verdict must say "the polar-H chain", not "H nodes".
- The sel shard sha256 matches the value registered by the earlier ensemble work (`6d4f10a5...`).
