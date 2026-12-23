# Triangle update in the 500K distance front (M1)

Frozen 2026-12-19 (rules revised the same day by the coordinator, before any F_tri training: Gate A demoted to a mechanism
check, Gate B alone decides). Status: PREPARED, not pushed. Nothing is trained.
No tail row (3,250,000 and above), official valid or test row is read. Inference is pure 2D (heavy-atom topology only).

## Open items before any push (none is a build failure)

1. The T4 slowdown of the triangle kernels is extrapolated, not measured (9.0 h against a 10.5 h wall cap; lanes pause and
   resume). Cost of the run: about 18 T4 hours (9.0 h per lane, two lanes in one kernel, 9 h of quota).
2. No `audit` or adjudicator review of the commit yet. Owner and datasets: see "Platform" below.

## Question

The oracle diagnostic (`pcqm_distance_oracle_bands_500k_20261219`) puts the C1 loss that true distances would remove in
3-hop pairs (16.1 meV) and 4-6-hop pairs (18.6 meV) of flexible molecules. M1's expected-distance error is 0.035 A at
1 hop, 0.031 at 2, 0.131 at 3, 0.286 at 4-6 and 0.748 beyond 6. M1 has no triplet update; TGT (arXiv 2402.04538) credits
one with a distance cross-entropy drop of 1.270 to 1.199 and about -1.9 meV in the gap.
Does a triangle update on the 32-wide pair state, in the front only, lower the gap error of the unchanged C1 back (the
decision), and does it do so through lower 3-hop and 4-6-hop distance error in M1 (the mechanism check)?

## Prior evidence read first (RML `lookup`, closed lines)

- `pcqm-gptrans-real-tri-pair` (triangle pair update inside the direct-gap GPTrans): 100K -1.67 meV, 500K -0.66 meV,
  NEGATIVE_UNDER_CONTRACT (below gate). That put the update in the gap model; here it sits in the distance front.
- `pcqm_tgt_sub20m_500k_20261208`: a 19.4M front with a triangle update and an angle head (A1, confounded with width)
  lowered `mae_ge4` only from 0.3848 to 0.3805 A (-1.1%) and its chain scored 93.13 meV (+1.45 vs C1). So a front-only
  gain of any size has no unconfounded precedent here; this run is the unconfounded test.

## Change (one thing)

`F_tri` = the accepted 500K front M1 (GPTrans-T, 12 layers, node 256, pair 32, 64 bins on 0-8 A) plus a triangle
multiplicative update (AlphaFold-2 style: outgoing and incoming edges, gated, hidden 32, one layer norm over both)
added to the pair state after every second block (blocks 2, 4, ..., 12). It adds 70,080 parameters (5,883,745 to
5,953,825 with the head, +1.19%): not a capacity test. The sum over k runs over real atoms only; the virtual graph node
and padding are zero in a and b, so the update is exactly zero there (checked in `check_tri.py`, with
batch-composition invariance 5e-7). The output projection starts at zero, so F_tri begins as the control function
(`check_tri.py`: init logits identical). Code: `tri_model.py`; the hooks run before the owner's capture hook on the last
block, so the 64-bin head sees the pair state after the last update. Why every second block: the first design (every
block) needs 5.5 GB VRAM on the largest batch and 2.4x the control step; every second block needs 3.8 GB and 1.68x
(`bench_tri.py`, measured below).

Unchanged: data rows [0, 500000), loss (per-molecule-mean 64-bin hard CE), 64 bins, AdamW lr 1e-3 / wd 0.05 / clip 1 /
EMA 0.999, warmup 4 + cosine over the pass count, fp32, batch 256 size-sorted, batch order and dropout stream from
`train_config.json` seed 42. The front trains 35 passes (see Controls). Back half: the owner exrbf C1 recipe, 20 passes,
frozen F_tri front (dropout on while training, eval mode when scoring), initialised from the accepted M2_sigma015
(sha256 `00165a4e...9616e68`, trained without any M1). C1 is trained on F_tri's own expected distances exactly as in
`pcqm_tgt_stage3_exrbf_500k_20261206`.

In-sample exposure (copied, not changed): the owner pipeline precomputes nothing. At every C1 step the frozen front is
run live on the train rows it was trained on. F_tri may fit the train rows tighter than the control. `score_tri.py`
reports each front's error on train rows [0, 50000) next to dev, so the gap is visible; no gate uses it.

## Lanes (one Kaggle dual-T4 kernel, `pair.json`)

| Lane | Front init seed | Stages |
|---|---|---|
| `tri_s42` | 42 (the control's init; the F_tri modules draw their own stream) | A front 35 passes, B C1 20 passes |
| `tri_s43` | 43 | same |

Seed handling, checked in the source: since commit 3d2333038 the backbone init follows `recipe.seed`, and the owner
`models.bare_backbone()` crashes without a recipe, so `tri_chain.py` uses the `polar_chain.patch` builder with the
lane's `--init-seed`. Lane 2 therefore has an independent front init (and independent triangle init). It shares the batch
order, dropout stream and the M2 init with lane 1 (seed 42 in `train_config.json`), so it is an init replicate, not a
full-seed replicate. Seed 42 shares init, data order and recipe with `control35_s42`, but that control trained on the
local RTX 5060 and F_tri trains on a Kaggle T4, so platform and kernel nondeterminism are mixed into the paired difference.
Bound: the polar-H decision recorded T4 heavy 35-pass chains within 0.4 meV of the local seed-42 chain on dev.

## Controls (read-only; scored with the same code on the same rows)

Each control keeps its per-row C1 dev predictions, so every number below is recomputed on the gate rows
(`evidence/score_harness_check_STANDIN.json`, key `c1_controls`; the 50,000-row values reproduce the earlier records).

| Control | Front | C1 dev K=1, 49,000 rows (gate) | 50,000 rows |
|---|---|---|---|
| `control60_s42` | accepted 60-pass front, `retrieved_stage1_v2/.../M1_molmean` | 92.005 meV | 91.676 |
| `control35_s42` | `front-short35-20261215/M1_molmean` (35 passes, seed 42, local GPU) | 91.490 | 91.212 |
| `control35_s43` | polar-H replicate heavy chain, init 43, 35 passes (T4; own M2 init 43, not the accepted M2) | 91.547 | 91.270 |

Front mode MAE on the gate rows (overall / 3 hops / 4-6 hops, A): `control60_s42` 0.2145 / 0.1400 / 0.3144;
`control35_s42` 0.2155 / 0.1399 / 0.3141; `control35_s43` 0.2154 / 0.1399 / 0.3143. On all 50,000 rows the first is 0.2136,
the number in `gate1.json`.

F_tri uses 35 passes, so the matched control is the 35-pass one. The brief's 91.676 belongs to the 60-pass chain on
50,000 rows; on the gate rows the 60-pass chain scores 92.005, so "control minus 3.0" is 89.0, and the matched 35-pass
bar is 88.49 (seed 42) or 88.55 (seed 43). Both apply, so the effective bar is the matched one. The brief's literal
88.7 on 50,000 rows is reported next to them.

## Rows

Train [0, 500000). Dev gate rows [501000, 550000), 49,000 rows (dev rows below 501000 are within 1000 rows of a training
row; `molgap.router.assert_disjoint_split`, gap 1000, is called by `score_tri.py` on the scored rows). Used many times.
The 50,000-row figures are kept only for the harness check against `gate1.json` and for the brief's literal numbers.
Train slice [0, 50000) for the exposure report only. No row of the tail holdout, sel shard, official valid or test is read.

## Gates (frozen 2026-12-19; `score_tri.py` implements exactly this map)

Front metric (reported evidence): mode-bin distance error of heavy-atom pairs i < j with true distance < 8 A, by
shortest-path hops (1, 2, 3, 4-6, 7+) and overall, on the gate rows. Its 50,000-row overall equals `mae_all` of
`stage1_train.py`; the harness check requires `control60_s42` to reproduce 0.213558 within 2e-4 (else INVALID).

- **Gate B (decisive, per seed):** C1 dev K=1 MAE on the gate rows (final EMA, no checkpoint picked) <= `control60_s42` - 3.0
  (89.005) and <= matched control - 3.0 (88.490 for seed 42, 88.547 for seed 43); the matched bar is the effective one. The
  3.0 meV step is the frozen C1 bar of the brief. Report only: paired difference to `control60_s42`, `control35_s42` and the
  matched control with the widest row-block 95% interval (`molgap.router.block_bootstrap_widest`), the 50,000-row MAE and
  whether it is <= 88.7.
- **Mechanism check (never decides):** for each seed, the 3-hop and 4-6-hop front MAE of F_tri against `control60_s42` and
  the matched 35-pass control (`control35_s42` for seed 42, `control35_s43` for seed 43). Overall and the 1, 2, 3, 4-6 and
  7+ hop MAEs are reported against both controls in every case. There is no overall front bar in the verdict.
- **Verdict:**
  - both seeds pass B -> **PASS**, tagged `explained` when the 3-hop and the 4-6-hop front MAE are below both controls in
    both seeds, otherwise **PASS_B_UNEXPLAINED** (a chain gain without the predicted front mechanism: do not scale it on
    the mechanism story);
  - one seed passes B -> **BELOW_GATE** (run a third and fourth init before any claim);
  - neither passes B -> **NEGATIVE**: close "triangle update in M1 at 500K, every second block" for this recipe;
  - missing or unfinished lanes -> INCOMPLETE, not negative. A non-finite loss stops the run (the engine raises);
    that is INCONCLUSIVE.
- No early stop and no snapshot choice from curves. The front is read on its final EMA, C1 on its final EMA.

Noise: the 35-pass heavy chain at inits 43-46 scored 91.27, 91.20, 91.60, 91.20 (sd 0.19) on 50,000 dev rows, so a 3.0 meV
bar sits far outside init noise.

## Platform (checked 2026-12-19, read-only)

Pair owner `kaseichou` (the owner of the 60-pass-front C1 pair `pcqm_c1_passes40_500k_20261216/pair_s42.json`, which mounted
`molgap-c1-fronts-500k-v1` and the `pcqm500k-dft` data preset). Kernel `kaseichou/molgap-front-triangle-500k`. Datasets
attached by `arm.json`: the `pcqm500k-dft` preset (fixed 500K shards and DFT sidecar, read-only mirrors), and
`molgap-c1-fronts-500k-v1` (needed file `m2_heavy.pt`, the accepted M2_sigma015, sha256 `00165a4e...9616e68`). No other file
is read: the front is trained in the kernel, the controls are scored locally.

## Cost (measured locally, scaled)

Local RTX 5060, fp32, 60 size-stratified train batches, `bench_tri.py` (`evidence/bench_every2_local.json`; every block: `evidence/bench_every1_local.json`):
control 0.0812 s/step (158.7 s/pass estimated, the real logged pass is 183 s with eval), F_tri 0.1362 s/step (266.2 s/pass),
step ratio 1.68. Frozen-front forward (used by every C1 step): 59.9 s/pass control, 105.8 s/pass F_tri (+45.9 s).
Peak VRAM on the batch with most pairs (256 graphs, 18 atoms): 3.82 GB (control 2.04 GB). T4 time scales the logged control
by the same factor: the polar-H replicate logged 3.45 h for the 35-pass front and 2.6 h for the C1 stage on T4 (1.93x the
local 183 s/pass). Front 35 passes: 3.45 h x 1.68 = 5.85 h. C1 20 passes: 2.6 h + 1.1 x 45.9 s x 1.93 x 20 / 3600 = 3.15 h.
One lane = 9.0 h on one T4; the two lanes run side by side in one kernel (wall cap 10.5 h, one session of quota).
The T4 figure assumes the local-to-T4 factor of the control holds for the triangle kernels; it is not measured on a T4.

## Local checks before the push (RTX 5060 through `local_sched.py`, 2,000-row slices, fp32)

- `check_tri.py` (CPU): 5,953,825 parameters (+70,080); init logits identical to the control; update exactly zero at
  padding and the virtual node; same molecule alone vs in a padded batch differs by 5e-7.
- Front, 3 passes: `--wall-seconds 1` exits 2 after pass 1 (PAUSED.json), the rerun resumes and completes (exit 0,
  `final_ema.pt` with the F_tri config in its identity). C1, 3 passes on that front and the accepted M2: same pause and
  resume; `dev_predictions.npz` has the owner format (`source_idx`, `k1_single`, `k8_*`); `frozen_m1_unchanged` true.
- `score_tri.py` run once with the smoke front and the seed-42 35-pass C1 as stand-ins (`evidence/score_harness_check_STANDIN.json`, `"standin": true`; the verdict map was exercised there and then its verdict and per-seed gates were removed from the file so it cannot read as a result):
  harness check passes (`control60` 0.213563 vs 0.213558); on the 50,000 rows the paired delta `control35_s42` minus
  `control60_s42` reproduces the -0.46 meV of `pcqm_front_short35_500k_20261215/decision.md`; the gate-row control numbers
  above come from this run. `check_tri.py` also proves the hook order: with every update zero except the last block's,
  a non-zero last update still moves the logits.
- Bench history: two early runs of the every-block design show 24-25x step times. They fit VRAM spill (6.5 GB reserved,
  0.4 GB free on an 8 GB card shared with the desktop), not an instability; the clean every-block run is
  `evidence/bench_every1_local.json`. The chosen design peaks at 3.8 GB, far under a T4's 16 GB.
- `pair.py plan`: fits one run, 9.0 h per lane, idle share 0.0, lanes comparable. No push, no network.
- Not run: any full pass (the cost above is an extrapolation) and anything on a T4.

## Limits

1. Two inits, one recipe, one front length (35 passes), one placement (every second block, hidden 32). A negative closes
   this design, not triangle updates in general; triplet attention and every-block placement are untested.
2. The accepted-M2 init and the batch order are shared between the lanes.
3. GPU kernels are not deterministic: some of the seed-42 gap to `control35_s42` is not the triangle.
4. The bars come from the brief; the matched 35-pass bar is stricter than the brief's by 0.5 meV.
5. The front check uses the mode-bin distance, the same statistic as the accepted gate; the oracle used the expected distance.
   C1 consumes the full probability vector, so a better mode MAE need not mean a better C1 input; Gate B decides.

## Commands (from the checkout root; nothing here pushes)

```
python experiments/pcqm_front_triangle_500k_20261219/check_tri.py                       # CPU: params, init identity, masking
python platforms/kaggle/pair.py plan experiments/pcqm_front_triangle_500k_20261219/pair.json
python platforms/kaggle/pair.py push experiments/pcqm_front_triangle_500k_20261219/pair.json --execute   # needs the user's yes
python experiments/pcqm_front_triangle_500k_20261219/score_tri.py --lane 42=<retrieved>/tri_s42 --lane 43=<retrieved>/tri_s43 --out result.json
```
