# Protocol: does the polar-H gain replicate with the whole chain retrained on one platform?

Frozen 2026-12-16, before any GPU step. Kaggle T4 x2 (kaggle2, owner kaseichou), one kernel. No tail row (3,250,000 and above),
official valid or test row is read. Inference is pure 2D.

## Question

The 500K polar-H chain (explicit N-H / O-H / S-H nodes) beat the 35-pass heavy-atom chain by 1.80 meV (dev) and
2.62 meV (sel) in `pcqm_front_short35_500k_20261215`. That was one run per chain, the two back inits were pretrained
on different machines (heavy M2 on Kaggle, polar M2 on the local 5060), and no noise between independently
pretrained chains was ever measured. Does the gain appear again?

## Lanes (identical except for the hydrogens)

| Lane | GPU | Stage A | Stage B | Stage C |
|---|---|---|---|---|
| `heavy` | 0 | M2: `stage2_train.py` arm M2_sigma015, 50 passes | M1: `stage1_train.py` arm M1_molmean, 35 passes | C1: `exrbf_train.py` arm C1_exrbf_frozen, 20 passes |
| `polar` | 1 | the same | the same | the same |

- `polar_chain.py` runs the owner trainers. It changes two things: the backbone init seed is 43 in both lanes (the
  accepted models used the hard-coded 42), and `--polar-h` appends H nodes to every loaded cohort in the polar lane.
- Data: fixed 500K (train rows 0-499,999, dev rows 500,000-549,999) and its DFT sidecar; polar overlay
  `polar_h_550k.pt`, sha256 `85accf49662d9a85952a18ad9bafb360c3668941b52cdd41b60af9ac774301b3`, rows 0-549,999,
  731,291 H atoms, 0 coordinate, element or H-count mismatches against the official DFT SDF.
- DFT coordinates are training labels and inputs of M2 only. C1 predicts from 2D input. The polar H nodes follow from
  the 2D H counts (checked on dev: 0 mismatches).

## Endpoint and rule

Difference of per-molecule absolute gap error, polar minus heavy, this run; `block_bootstrap_widest`; negative is
better. Two blocks: dev rows 500,000-549,999 (K=1 predictions of the kernel) and sel rows 600,000-649,999 (pure-2D
inference on the retrieved weights, run locally; sel was used before by the ensemble work and by the short35 rule).

- REPLICATED: the 95% interval's upper end is below 0 on both blocks. The polar-H chain then enters the planning of
  the next larger-scale recipe.
- NOT REPLICATED: any other result. No larger-scale use; the line needs a new reason to reopen.
- INCOMPLETE: a lane did not finish 50 + 35 + 20 passes. A paused kernel is resumed; it is not judged.

Report only, no decision: each lane against the seed-42 short35 and 60-pass heavy chains and the seed-42 polar chain;
heavy(43) minus heavy short35(42) as the first measure of noise between independently pretrained chains; dev CE and
distance error. Fixed endpoints only; no early stop and no snapshot choice from curves.

## Limits

- One run per chain. A pass is one replication, not a noise estimate.
- The claim is about the whole chain (M2, M1 and C1 all see the H nodes), not about one stage.
- The comparison with seed-42 runs mixes platforms; the primary comparison does not.

## Cost and resume

kaggle2, one dual-T4 session. Stages checkpoint every pass; a session that reaches its wall cap pauses and is pushed
again from the same commit. The queued local job `pcqm_c1_indep_m2_500k_20261216` pretrains the same heavy M2 recipe
with init seed 43; it is not touched.

## Checks before the push

- CPU: the polar augmentation in `polar_chain.py` equals the original polar-H augmentation array for array on the
  50,000 dev molecules; the seeded backbone rebuilds the accepted init at seed 42 and differs at seed 43.
- CPU: every stage's kernel arguments are accepted by its trainer up to the data load; only the polar lane patches the
  cohort.
- `pair.py plan`: import closure complete; 10.7 h (heavy) and 11.5 h (polar) estimated against an 11.75 h cap.
- Not run: a GPU smoke test. The local card was held by the queued independent-M2 job. A start-up fault would stop the
  kernel in its first stage; read the log about 15 minutes after the push.

## Addendum: second retrained pair, init seed 44 (added before any result of seed 43 was read)

`pair_seed44.json` runs the same two lanes with `--init-seed 44` on kaggle3 (owner nvoid912). The rule above applies
to each pair by itself. Both pairs are reported; the polar-H chain counts as replicated at larger-scale planning only
if both say REPLICATED. heavy(44) minus heavy(43) is the second measure of noise between pretrained chains.

## Addendum 2: init seeds 45 and 46 on kaggle1 (added before any result of any pair was read)

`pair_seed45.json` and `pair_seed46.json` (owner nothingnessvoid) repeat the two lanes with seeds 45 and 46. Each pair
is judged by the rule above. This replaces Addendum 1's "both" sentence: across the four pairs (43-46) the polar-H
chain counts as replicated for larger-scale planning only if at least three say REPLICATED and no pair has a positive
difference on either block.

Report only, no decision: the spread of the heavy chains and of the polar chains across seeds (noise between
independently pretrained chains), and the error of averaged predictions of independently pretrained chains (the
question of the local independent-M2 job, on a larger set).
