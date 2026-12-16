# Decision (2026-12-16)

Rule: `protocol.md`. Both seeds scored on dev rows [501000, 550000), 49,000 rows, block-widest bootstrap. No tail, no official valid.

| Seed | Control meV | Big meV | Delta (big - control) | 95% CI | Verdict |
|---|---|---|---|---|---|
| 42 | 99.002 | 97.568 | -1.434 | [-2.739, -0.056] | BELOW_GATE |
| 43 | 99.286 | 97.106 | -2.180 | [-3.516, -0.959] | PASS |
| mean | 99.144 | 97.337 | -1.807 | | both negative, mean <= -1.0 |

**Verdict: PASS** (seed-43 rule: two-seed mean <= -1.0 and both seeds negative).

Parameters: control 5,886,945, big 23,898,861 (4.06x). Time per pass about 1.5x (seed 43: 468 s vs 313-347 s).

Fit reading (seed 43): train-slice MAE control 75.5, big 60.7; generalisation gap (dev - train slice) 23.8 vs 36.4. Big memorises more, and still wins on dev. Seed 42 gave the same shape (22.4 vs 35.8).

Caveats:
- Found 2026-12-16: the back-end's backbone is built under a fixed seed 42 (`shaped_model.py`, `shaped_backbone`), so seeds 42 and 43 share the backbone init. They differ in head init, batch order and dropout only. The two seeds are real training-noise replicates, but they do not sample backbone init noise. The 1.33 meV init range may be larger than the seed-to-seed spread seen here; the gain (mean -1.81) is less certain than two independent inits would make it.
- Control here (99.1) is weaker than the production C1 (91.68), most likely because production C1 starts from the pretrained Stage 2 M2 denoiser (`exrbf_train.py:311` passes `accepted_model("m2")` as `m3`; `protocol.md:17`) while both capacity arms train from scratch (`train_c1_arm.py:43`); the dev rows also differ by a 1000-row offset (minor). So the -1.81 meV holds only in the from-scratch regime: a wider back cannot reuse the existing M2, and the pretrained-regime capacity question is untested (insufficient_evidence). All production C1 seeds start from the same M2 weights, so they share init by construction.
- Two seeds. Init range at 500K is 1.33 meV; the mean gain (1.81) is above it, the seed-42 gain alone was not.
- Row bootstrap does not include training randomness.

Ensemble-member test (`ENSEMBLE_TEST.md`): E4 86.852 -> E4+big 87.026 meV (delta +0.174, CI [-0.161, +0.456]): NOT PASS.

**Recommendation: do not adopt the big back end; do not go to full scale on capacity.**

## Terminal attribution (2026-12-16)

- Validity: contract, source, data, runtime and artifacts are usable (local RTX 5060, fp32, final EMA, K=1, pure 2D, no checkpoint picked). The reference is the same-job from-scratch control, not a strict reference.
- Effect: s42 -1.434 (BELOW_GATE), s43 -2.180 (PASS), mean -1.807; as an ensemble member +0.174 (NOT PASS).
- Train vs dev (s43, final EMA, eval mode, control/big): train rows [0, 49000) 75.5/60.7, dev 99.3/97.1.
- Exposure: equal for both arms, 20 passes x 500,000 graphs, batch 256 (accum 2), endpoint = pass 20. Whether the gain still moves: not assessed. No row slice was pre-declared or analysed.
- Cost and roles: pass wall time for both arms 4.65 h (s42) and 4.78 h (s43) on one RTX 5060. Development rows consumed; tail, official valid and test untouched.
- Contradicted: that extra memorisation makes big worse than control on dev. Compatible: a small real width gain. Unidentifiable: gain vs backbone-init noise (the 1.33 meV floor does not match seeds that share the backbone init, insufficient_evidence) and the pretrained regime.
- Cheapest discriminator, not run: a seed pair with independent backbone init (`shaped_backbone(init_seed=...)`).
