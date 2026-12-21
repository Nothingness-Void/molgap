# Protocol: C1 back trained with Muon instead of AdamW (500K, local, one seed, pre-registered)

Frozen 2026-12-21 before any training pass of this experiment. Local RTX 5060 only, one GPU job at a time, `num_workers` 0. Tail
holdout (rows >= 3,250,000), official valid and test are never read.

**Expectation is low.** An Opus estimate puts P(delta <= -3 meV) near 5%. This is a tuning arm. It runs because the human asked that
the GPU not sit idle overnight, not because the evidence points at the optimiser. The earlier K1 Muon + wd 0.05 result (-1.39 meV,
CI [-2.02, -0.77], single-stage K1) is the only prior; this recipe is a fine-tune from AdamW-pretrained weights, a different regime.

## Question
Does the C1 back, fine-tuned with Muon on its 2D hidden weight matrices, score lower on pure-2D dev than the matched AdamW control?

## Arm `muon_c1` (seed 42)
Same as the control (`front-short35-20261215/c1`): frozen front M1 (35 passes, hash `c5b2b06d`), back init M2 (`M2_sigma015`, hash
`460698c2`), train rows [0, 500000), 20 passes, batch 256 size-sorted, lr 2.75e-4 cosine to 1e-6 without warmup, decoupled wd 0.05,
clip 1, EMA 0.999, lambda_denoise 0.5, fp32, batch-order and dropout seed 42. **One change:** the optimiser. `muon_c1.py` swaps the
engine's fused AdamW for `BatchedMuonAdamW` and `parameter_groups` of the archived K1 module (git tag `pre-infra-slim-20261209`,
`src/molgap/k1_muon.py`, loaded unchanged; its sha256 enters the resume identity). Muon covers every `nn.Linear` 2D weight outside
`head` (the distance-denoise head) and outside `backbone.readout.*` (the gap output stack, which is this model's output layer; the K1 rule
excludes only a module named `head`, so `muon_c1.py` moves the readout to AdamW after calling it; Opus review finding B1); embeddings,
norms, biases, convolutions, `head`, the readout stay AdamW (betas 0.9/0.999, eps 1e-8). Muon: momentum
0.95 (nesterov form), Newton-Schulz 5 steps with the K1 coefficients, step scaled by 0.2*sqrt(max dim) so the same lr and wd as the
control apply (the K1 Muon + wd recipe used its AdamW lr the same way). No tuning of lr, momentum or wd. Fused AdamW (control) versus
foreach AdamW (arm, non-Muon tensors) differ only in rounding.
Smoke check: loss finite and falling over a few hundred steps. If it diverges, the K1 recipe documents no fallback: stop and report,
do not tune. Dev scoring and the per-pass dev monitor use the same pure-2D path as the control.

## Matched control (reused; stored per-row dev predictions, final EMA, K=1)
`front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz`, dev MAE 91.490 meV on 49,000 rows. Reuse check as in
`pcqm_interp_train_500k_20261221`: the arm's `gate3_cloud.json` must show M1 `c5b2b06d`, M2 `460698c2` and the same `source` hashes
(`exrbf_train.py`, `infer_diag.py`, `runtime.py`, `train_config.json`); otherwise the control is not reused (stated in `decision.md`).

## Rows
Train [0, 500000). Gate rows dev [501000, 550000), 49,000 rows (`assert_disjoint_split` runs in the scorer). The per-pass dev monitor
(all 50,000 dev rows) is logged and never selects a snapshot, stop or choice: the final-pass EMA is the only model scored.

## Frozen rule (`score_muon.py`, the interpolated-distance scorer with this rule applied)
Metric: C1 dev K=1 final-EMA Gap MAE in meV; delta = arm - control on the same rows; row-level paired bootstrap, 10,000 resamples,
seed 0. K=8 and per-diameter-band deltas are reported, never decide.
- delta <= -1.0 meV: **POSITIVE_BELOW_GATE_ONE_SEED** (RML: `NEGATIVE_UNDER_CONTRACT`, failure mode `below_gate`; a second seed would be
  needed before any claim). One seed cannot give a PASS.
- delta > -1.0 meV: **NULL** (RML `NEGATIVE_UNDER_CONTRACT`, `below_gate`).
No second seed is run in this experiment either way.

## Cost, limits and safety
Control C1 wall 1.38 h; the interpolated-distance arm took 296 s/pass. Muon adds Newton-Schulz work (5 matmuls per matrix per step),
so the smoke measures seconds per pass; stop and report if the extrapolation passes 4.5 h. One GPU job at a time through
`platforms/local/local_sched.py`; watchdog: host RAM free < 3 GB (scheduler requeues, run resumes from its pass checkpoint) or the
whole card above 7.2 GB (`TGT_VRAM_LIMIT_GB`).

## Commands (worktree root; artifacts outside git in `D:/molgap-artifacts/muon-c1-20261221/`)
```
python experiments/pcqm_muon_c1_500k_20261221/muon_c1.py --m1 D:/molgap-artifacts/front-short35-20261215/M1_molmean/final_ema.pt --m2 D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt --out D:/molgap-artifacts/muon-c1-20261221/s42 --init-seed 42
python experiments/pcqm_muon_c1_500k_20261221/score_muon.py
```
The same command resumes a paused or preempted run.
