# ACC-1: zero-training mixed-front ensemble (PCQM4Mv2 gap)

Goal: beat the C1-fine weight soup (90.33 meV) on dev rows [500000,550000). Target: dev MAE <= 89.33 meV.
No training. Pure 2D inference (only MODEL_FIELDS reach the model; no pos, no DFT sidecar, no 3D).
Status: code and 256-row CPU smoke done. The full run needs the GPU (GPU_REQUEST.md). No full dev or Sel score exists yet.

## Pool (20 members, all K=1, eval mode)
Row standard for every member: its training read Cohort role=train from the fixed manifest (sha 630d3004...), which raises unless
the rows are source_idx [0,500000) (sidecar.py:82,84,97; engine load_data); checkpoint identity rows=null. Config-level evidence,
no per-row log. All inference is pure 2D (to_device_pure2d only). "Trained with 3D distances" is not an exclusion reason.
Ref = recorded dev predictions or abs errors; 256-row CPU dev MAE matched every ref (|delta| < 0.01 meV). Pair = (front, back recipe).

| Member | Front -> back | Pair | Ref |
|---|---|---|---|
| c1@{m1_molmean, m1_softbin, base, recycle, tri, tri_recycle, l1head, reg, fine, half, half_fine, base_s43, fine_s43} | that front -> C1 (Expected-RBF, 5.9M) | name\|C1 | 6 have one (c1_*.npy), 7 none |
| soup@fine | fine -> mean of 4 C1-on-fine seeds | fine\|C1 | c1fine_soup |
| u1_unified | one unified two-pass net, 18.6M | U1 | dev_predictions |
| s3_smallA_bigB, s3_smallA_bigB_sigma020 | S1_smallA front -> own big back (15.5M) | S3 recipe each | dev_predictions |
| s3_A1_M2 | A1_bigA_tri front -> M2 back (Expected-RBF) | A1\|M2 | dev_predictions |
| d3full_s42@m1_molmean, d3full_s43@m1_molmean | M1_molmean argmax distances -> DeMol3D D3_full (12.2M) | m1_molmean\|D3_full | dev_predictions k1_single |

Family code runs in a subprocess per member (own module names). sub20m code: archive-slim worktree
pcqm_tgt_sub20m_500k_20261208 (train_sub20m.py:328 load_data; verify_local.py:75-76 Cohort); D3 code: pcqm_tgt_demol_3d_500k_20261205
(D3 sidecar.py:81 FIXED_SHA, :95-117 role train + order; eval_gates.py:152,184,199 to_device_pure2d). Dev reproduction: sub20m and
D3 match their stored dev predictions to 1e-5 meV on 256 rows. D3 cells are rebuilt from topology with the same function as the cache.
Excluded: teacher (3.25M rows), m1_full, foldB, c1_crossfit, c1_control, c1_mirror_*, n250k, n100k (task owner; PROGRESS.md).
Not in the pool: sub20m A1/A2/S1/S2 alone (front or back halves, no gap output).

## Row-coverage clause
Only members with training rows proven inside [0,500000) enter the pool. Members with config-level evidence only
(sub20m U1/S3/A1, teacher-free D3 if not built) are secondary and report-only. If a selected member is later shown to have
trained on any row in [500000,550000) or [600000,650000), the result is void; rerun the frozen rule without it and report both.
(Config-level evidence is the standard for every pool member above, C1 members included.)

## Pre-registered rule (select_and_score.py; every step is printed)
1. Pool = members with both npz files present and the dev reproduction check passed (members without a recorded file: pass if
   finite; flagged "no reference"). soup@fine is the reference and also a candidate.
2. Constraint: at most one member per (front checkpoint, back recipe) pair (c1@fine and soup@fine share (fine, C1 recipe), so one of them;
   d3full s42 and s43 share (M1_molmean, D3_full), so one; c1@m1_molmean and d3full differ in back recipe, so both are allowed).
3. On Sel rows [600000,650000) only: start from the member with the lowest single Sel MAE. Greedy: add the allowed member whose
   addition gives the lowest Sel MAE of the equal-weight mean of predictions. Always add until 3 members. Add a 4th only if it
   lowers Sel MAE by >= 0.5 meV versus the 3-member set. Stop at 4. Ties within 1e-6 eV: lower single Sel MAE wins, then name
   order. No weights, no calibration, no dev access during selection (dev files are loaded only after the set is frozen;
   selection.json is written first, with a sha256, then dev is scored).
4. Dev, once: ensemble MAE; reference = soup@fine dev predictions from the same script. Paired per-row diff
   d = |ens - y| - |soup - y| on rows aligned by source_idx (assert equal sets). Block bootstrap: 10,000 draws, blocks of 500
   contiguous rows (100 blocks, resample blocks with replacement), RNG numpy default_rng(20261212), 95% percentile CI of
   mean(d). PASS iff dev MAE <= 89.33 meV AND CI upper < 0.
5. Report-only extras (never change the verdict): best single on Sel and dev; Sel gain of ensemble vs best single (ACC-2 step 0
   needs >= 2.5 meV); all-pool equal mean on dev; soup dev MAE vs recorded 90.33.
6. A second run of step 4 is refused if result.json exists (needs --force-rescore, which is logged).
## Gates
G0 inputs: shard sha256, featurization store = fixed set, labels = raw CSV (inputs_check.json, passed on CPU).
G1 reproduction: per member |delta dev MAE| <= 0.05 meV vs the recorded file (members without a file only need finite output).
G2 selection frozen and hashed before dev is opened. G3 verdict as in step 4.
## Expected result and why it may miss
Expected 89.1-89.3 meV, with a real chance of missing. Source: random-subset curve of 18 dev models, n=3 -> 89.3, n=4 -> 89.1
(ceiling-push PROGRESS.md:177). The pool now has 6 non-C1 backs (U1, 3 S3, A1-M2, D3), like that curve; but 14 of 20 members share the
C1 back and one member per pair is allowed, so correlation may still be higher. Other risks: the Sel ranking may not carry over to
dev (different 50K slice); the greedy set may favour one family. Single K=1 dev MAE of the new members: 91.5-95.2 meV (weaker than C1).
Cost: members x 0.316 ms per molecule (estimate; RTX 5060, batch 256, K=1, neural_dist decision.md:44); bigger backs (18-19M) cost more:
CPU 256-row timings 1.1-2.4 s (U1 2.4) vs 0.7-0.9 s for C1 members.

## Data and approval
Dev rows come from the fixed 500K set (shard 0010). Sel rows are official train rows [600000,650000) from the full-set topology
store (shard 0012, sha256 6d4f10a5...). They are not tail and not official valid, but using them for selection needs user approval.
Scripts refuse any row outside the two ranges (so also rows >= 3,250,000). Official valid is never read.
