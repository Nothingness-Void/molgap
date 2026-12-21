# CIP R/S chirality feature in the 500K front M1 and the C1 back (local, seed 42)

Frozen 2026-12-19 before any training pass and before any CIP-trained prediction exists. Local RTX 5060 only. No Kaggle,
Colab or IMS. No tail row (>= 3,250,000), sel row, official valid or test row is read. Inference is pure 2D.

## Question

The OGB atom feature column 1 is the RDKit chiral tag (CW / CCW). Which of the two a stereocentre gets depends on the order
in which its neighbours appear in the SMILES string, not on the molecule. A permutation-equivariant network cannot see
that order, so the tag is close to noise as a chirality signal. Mining finding 11
(`D:/molgap-artifacts/mining-20261214/FINDINGS.md`): a random-order rewrite of the same molecule changes 51.3% of the tags
while the CIP R/S labels stay 100% identical; molecules with chiral marks carry +14.4 meV [12.0, 16.9] extra gap error.
Does replacing the tag by the order-independent CIP label, in the front M1 and the C1 back, lower the C1 dev error, and does
it do so on the chiral-marked molecules?

## Where the tag enters (checked in source)

OGB `smiles2graph` writes 9 integer atom features. Column 1 is `str(atom.GetChiralTag())` indexed in
`[CHI_UNSPECIFIED, CHI_TETRAHEDRAL_CW, CHI_TETRAHEDRAL_CCW, CHI_OTHER, misc]`. The fixed 500K shards store these columns in
`data.x`; `sidecar.Cohort` (owner `pcqm_tgt_neural_dist_500k_20261204`) concatenates them into `Cohort.x` and `make_batch`
feeds them to both front and back (`exrbf_train` builds its own `Cohort`s). The change is made once, where `Cohort.x` is
built (`cip_chain.install_cip`), so front training, C1 training, the frozen front inside C1 and dev scoring all read the same
column. No shared file is edited.

## Change (one thing)

Column 1 of every atom: tag (0/1/2) becomes the CIP slot: R or r -> 1 (the CW slot), S or s -> 2 (the CCW slot), no CIP
label -> 0. Lower-case r/s (pseudo-asymmetric centres, order-independent as well) share the R/S slots. The embedding table,
parameter count and architecture are unchanged. Labels: RDKit 2025.03.5 `rdCIPLabeler.AssignCIPLabels` on each molecule's own
OGB SMILES (`cip_labels.py`, cache `D:/molgap-artifacts/cip-chirality-20261219/cip_labels_550k.npz`, outside git). The cache is
checked against the shard tags at load time (every atom of rows [0, 550000) must match; otherwise the run stops).

## Arm and control

| | Front M1 | Back C1 |
|---|---|---|
| Control (`front-short35-20261215`, local RTX 5060, seed 42) | 35 passes, tags | 20 passes, tags, start = accepted M2_sigma015 |
| `F_cip` (this run) | 35 passes, CIP labels | 20 passes, CIP labels, same M2 start, frozen CIP front |

Unchanged: rows, loss, 64 bins, AdamW lr 1e-3 / wd 0.05 / clip 1 / EMA 0.999, warmup 4 + cosine, fp32, batch 256 size-sorted,
`train_config.json` seed 42 for batch order and dropout, backbone init seed 42, C1 recipe of `exrbf_train.py` (lr 2.75e-4,
lambda_denoise 0.5), 20 passes. Same GPU, same code path (the polar-H seeded builder with seed 42, which equals the control's
backbone init: `check_cip.py` compares the two state dicts bit for bit).

Caveat stated before the result: M2_sigma015 was pretrained with the tag in column 1. C1 reuses its embedding slots for
R/S, so C1 starts from a model whose chirality slots meant "CW/CCW" and must relearn them; the 20-pass C1 may not fully
repay that. A null result therefore does not close "CIP feature with an M2 pretrained on CIP" (50 more passes). It is not run here.
GPU kernels are not deterministic; the control is a single run, so the paired difference contains run-to-run noise
(init spread of the 35-pass chain: sd 0.19 meV on 50,000 dev rows, from `pcqm_front_triangle_500k_20261219/protocol.md`).

## Rows

Train [0, 500000). Gate rows: dev [501000, 550000), 49,000 rows (rows below 501000 are within 1000 of a training row;
`molgap.router.assert_disjoint_split`, gap 1000, is called by `score_cip.py`). Used many times; this is the only scored set.
The score script opens no row above 549,999.

## Frozen rule (`score_cip.py` implements exactly this)

Statistic: delta = per-molecule absolute error of `F_cip` minus that of the matched control, on the 49,000 gate rows, both
read from the C1 dev K=1 prediction (`k1_single`, final EMA, no checkpoint picked), in meV. Negative is better. Control
predictions: `D:/molgap-artifacts/front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz` (sha256
`78435ff4341770163fe7a8bc1391265bdcae3e2e49143002fcb348af0c8b3025`; control C1 dev MAE 91.490 on the gate rows, 91.212 on 50,000).
Interval: paired block bootstrap, row blocks of 1000, 2,000 resamples, seed 0 (`molgap.router.paired_bootstrap_mean`).
The widest interval over blocks 1000/2000/5000 is printed as report-only.

Verdict, in this order:

1. **WORSE** if the CI lower bound of delta (all gate rows) is above 0.
2. **PROMOTE_FOR_REPLICATION** if delta <= -1.0 meV and the CI upper bound is below 0.
3. **LIMITED** if the chiral-marked subset has CI upper bound below 0 (any delta) but rule 2 did not hold.
4. **NULL** otherwise.

(WORSE is evaluated first so that a molecule-level loss cannot hide behind a chiral-subset gain. A PROMOTE needs a replication
with a second front init before any claim; this run is one seed.)

Subsets, reported always: chiral-marked = molecules with any atom whose RDKit tag is non-zero (equivalently any specified
stereocentre; 47.5% of rows [0, 550000)); non-chiral = the rest. Each gets its own delta and interval. The chiral subset
is the rule-3 subset; the non-chiral subset is a control (it should not move: its inputs are identical).

Front readout (report only, never decides): mode-bin distance error (stage-1 `mae_all` statistic: heavy-atom pairs i < j with true
distance < 8 A) of the CIP front and of the control front, on the gate rows, by shortest-path hops 1, 2, 3, 4-6, 7+ and overall,
for all molecules and for the chiral subset. The ground-truth DFT distance is used only for this front score, never as an input.

No early stop and no snapshot choice from training curves. Both the front and C1 are read at their final EMA.

## Permutation and alignment evidence (before training)

`cip_labels.py perm`: 2,000 random molecules of rows [0, 550000) rewritten as random-order SMILES (one rewrite each), atoms
mapped back: CIP slots identical on 2000/2000 molecules (0 of 27,930 atoms differ); 49.6% of tagged atoms change their
tag (594 of 959 chiral molecules have at least one changed tag). Details in `PROGRESS.md`.
The cache holds 261,260 chiral-tagged molecules of 550,000; CIP labels exist on 261,137 of them (123 tagged molecules end
with no CIP label: 795 tagged atoms, 0.2% of the 432,737 tagged atoms), and no atom has a CIP label without a tag.

## Cost and platform

Control wall time on this machine: front 1.73 h, C1 1.38 h (`train_log.jsonl` pass seconds), so about 3.1 h plus loading and
the final K=1 and K=8 dev predictions: estimate 3.3 h. One job through `platforms/local/local_sched.py`, one GPU job at a
time, `num_workers = 0` (the owner engine has no loader workers), watchdog: abort when free host RAM < 3 GB or the whole card
passes 7.2 GB (the scheduler requeues a host-RAM stop and the chain resumes from its pass checkpoint).

## Commands (from the worktree root)

```
python experiments/pcqm_cip_chirality_500k_20261219/cip_labels.py build|perm      # labels and the permutation test (done)
python experiments/pcqm_cip_chirality_500k_20261219/check_cip.py                  # parameters, init identity, swap test
python experiments/pcqm_cip_chirality_500k_20261219/cip_chain.py --out D:/molgap-artifacts/cip-chirality-20261219/run_s42
python experiments/pcqm_cip_chirality_500k_20261219/score_cip.py --run D:/molgap-artifacts/cip-chirality-20261219/run_s42 --out result.json
```
