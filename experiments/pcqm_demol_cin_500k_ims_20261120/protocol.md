# DeMol-CIN 500K on IMS (F0 tail falsifier; J3-J5 candidates), 2026-11-20 evening, frozen before F0

## RML review (2026-11-20, before any run)
- Desktop RML (`cards --term demol|cellular|ring`): no card. DeMol-CIN lives only on `codex/exp/demol-cin-100k-20261118`.
- That branch's RML (`cards --term demol`): `T-pcqm-demol-cin-100k-20261118-r2-s42-demol_cin` is **INCONCLUSIVE** (`discriminator_missing`: strict block, runtime-certificate scope mismatch); its same-job control is CLOSED; the first attempt (`-s42-`) arms are ACTIVE (superseded by r2). No arm is closed as NEGATIVE_UNDER_CONTRACT or DUPLICATE_EVIDENCE.
- Closed neighbours (plan section 1): norm_ema, chemical_aux, width_500k, levers, late give-back A. None tested a cellular-complex model on a second seed or at 500K. So this question is new and decision-relevant: seed replication, tail check, platform transfer. No closed duplicate; no STOP.
- Status of the lead: one seed, dev-selected -4.80 meV at 100K (best of 60 passes on the same dev rows; final pass +0.00 to -1 meV). Single-seed evidence is weak. Nothing here is strict. Every IMS verdict is a non-strict nomination (Cutlass/GRIT precedent).

## Status of J3, J4, J5
Prepared only as rules. They are admitted only if ruling Q2-Q4 pass. See `admission.md` for the gate arithmetic written after the facts were read.


## Preregistered rules (verbatim from the weekend plan, section 2: F0, J3, J4, J5)

### Tonight, before any submit: F0, a local tail falsifier (not an IMS job)
- Score the two existing 100K s42 selected checkpoints (DeMol, pair_update_norm, same Kaggle
  job) on tail_holdout_v1 once each. Also score dev 100000:150000 with `--expect-dev-mae`
  0.134635 / 0.139440 as the scorer check.
- Why: the -4.80 was picked as the best of 60 passes on the same dev rows. The tail has no
  selection bias. This is the cheapest falsifier of the whole route.
- Rule (preregister first): Δtail = DeMol − GPT-T.
  - Δtail ≤ −2.0 meV: submit J1, J2, J3, J4 (and J5 if approved).
  - −2.0 < Δtail ≤ −1.0: submit J1 and J2 only.
  - Δtail > −1.0: submit nothing; record NO_TRAIN ("dev gain did not survive on the tail").
- Init file: `load_family_model` checks the state sha (`family_training_kernel.py:23-24`).
  Both 100K s42 recipes, DeMol included, bind state sha a65034da. That file is
  `G:\我的云端硬盘\MolGap\code\gptrans_init.pt` (file sha 27590c1a, 23,606,979 bytes; listed in
  `D:\molgap-artifacts\initializations\gptrans-width-500k-20261117\record.json`). It exists
  (checked). Copy it, check the sha, and pass it as `--initial-state` for both runs. If it fails
  the sha check, F0 cannot run, and J3-J5 are not submitted.
- Owner: the 500K branch (`codex/exp/demol-cin-500k-ims-20261120`), because F0 gates both branches.
- Cost: local 5060 eval only, about 10-20 min. It needs the scorer fix (P1a). No training,
  no DataLoader workers. The no-local-DeMol rule covers training through spawn workers, not
  this in-process eval, but watch handle count with `scratchpad\guard.py` anyway.

### J3 (rank 3): DeMol-CIN 500K, seed 42, on IMS
- Hypothesis: DeMol's gain transfers to 500K. Its 100K gain sat in aromatic, large
  conjugated and ≥3-ring molecules (`court\evidence_residuals.md` §5). Data scale may not
  remove that gap. Prior: 500K gains usually shrink (noisy nodes −4.84 → −1.8/−2.06), so
  expect −1 to −3 meV. Pass chance is modest.
- Spec: `ogb-train-500k-scnet-v1` with `development: true` (first use of the 500K dev view
  through this driver; check the manifest lists the dev shards), standalone, ncpus 16 if
  IMS RAM scales with cores (cache about 30 GB est.: 6 GB per 100K x 5.5), preflight 00:45:00,
  train 16:00:00, `--wall-s 55800`.
- Est. A100 time: 4.5-8 h (234,360 updates x 60-110 ms + 60 dev passes + about 5 min cache build).
- Data order: the `torch-pass-randperm` sampler uses its own generator, seed + pass
  (`family_training_data.py:186-188`). Seed 42 therefore gives the cohort's exact batch order.
  Architecture, init and the dropout stream differ.
- Rule: see J4 (read together).
- Risk: RAM (open question Q4); a pause needs a human to resubmit (Monday); skips the
  court's "100K s43 first" gate. Gated instead by F0 and needs explicit approval.

### J4 (rank 4): DeMol-CIN 500K, seed 43, on IMS
- Hypothesis: same as J3; gives DeMol seed spread at the scale that matters and a DeMol
  same-recipe 500K pair.
- Spec/time/risk: as J3 (4.5-8 h est.).
- Preregistered rules (J3+J4, tail_holdout_v1, each selected checkpoint scored once):
  - Transfer: G = 107.940 (cohort mean); Δ = mean(tail J3, tail J4) − G.
    - PASS (nominate a full-scale DeMol question; no adoption): Δ ≤ −3.0 (mean ≤ 104.94,
      the same bar as the E2 gate), and each DeMol tail ≤ 106.44 (G − 1.5), and for each
      DeMol seed the paired tail-row bootstrap upper bound < 0 against every cohort member.
    - INCONCLUSIVE: −3.0 < Δ ≤ −1.5, or the two seeds disagree.
    - NEGATIVE: Δ > −1.5. Close DeMol single-model 500K/full; no retries or wd/schedule grids.
    - If J5 ran and |shift| > 1.0, replace G by G + shift.
  - Hetero ensemble at 500K: Same = min(mean of the 6 GPT-T same-recipe pair MAEs,
    MAE(J3+J4)); Hetero = mean of the 8 DeMol×GPT-T pairs; P500 = Same − Hetero.
    Thresholds as in (b). Note: full-scale cross-recipe E already failed (−0.653 > −1.0), so
    a 500K pass only nominates a full-scale test.
  - Cost readout: DeMol train wall / J5 train wall (A100, measured from `train_log.jsonl`).
    If PASS and the ratio > 2.0, any full-scale run needs separate user approval.
  - Give-back readout: selected step (from `selected_model.pt["optimizer_step"]`) and
    dev MAE of the final EMA (`last_checkpoint.pt`, dev rows only, not tail). Descriptive only.
- If only one 500K seed is approved, run J3 only. The transfer rule then caps at
  INCONCLUSIVE unless tail J3 ≤ 104.94 and its bootstrap upper < 0 against all four.

### J5 (rank 5, depends on J3): GPT-T 500K init_s44 replay on IMS (platform control)
- Hypothesis: IMS A100/torch 2.7.1 vs Kaggle T4/torch 2.11 shifts the 500K tail by ≤ 1.0 meV,
  so the Kaggle cohort is a valid reference for J3/J4. It also helps read the queued
  Cutlass/GRIT 500K jobs, which are compared with the Kaggle s44 107.273.
- Spec: cohort init_s44 recipe rebound to the IMS 500K view and torch 2.7.1, no auxiliary
  EMA, `--initial-state s44.pt` (state sha ff949650...), seed 42, ncpus 8, train 08:00:00,
  `--wall-s 27000`.
- Est. A100 time: 1.5-3 h.
- Rule: shift = tail(J5) − 107.273.
  - |shift| ≤ 1.0: the cross-platform 500K reference is accepted.
  - 1.0 < |shift| ≤ 2.0: correct G by the shift and flag.
  - |shift| > 2.0: cross-platform 500K comparisons are invalid; the DeMol transfer verdict
    caps at INCONCLUSIVE unless DeMol beats J5 by ≥ 4.5.
- Risk: same untested non-standalone path as J2; init transport. Without J3 it has little value.


## Data roles and sealed roles
Train rows < 3,250,000 only. Dev = the view's own 50K rows. `tail_holdout_v1` (rows 3,250,000..3,378,605) is read only by the offline scorer, once per selected checkpoint, never to train, tune or select. Official valid and test: not read, not authorised. `sealed_roles` are all false in every run spec.

## Non-strict statement
IMS V4 has no Spec/package/runtime-certificate layer. Every verdict is a non-strict nomination. Single-model comparisons across platforms (Kaggle T4 torch 2.11 vs IMS A100 torch 2.7.1) are not allowed.

## Rulings (verbatim, Opus adjudicator 2026-11-20)

# IMS tonight rulings, 2026-11-20 (Opus adjudicator; user asleep, no questions allowed)
Base: ims_weekend_plan.md. Authority: user "do everything, then shut down"; 11-12 infra pre-approval; 11-19 Opus-check rule. No push, no official valid/test, no frozen-data rebuild, no spend beyond plan (≤ 5 runs, plan walltimes).

## 1. Rulings
- Q1 Jobs: J1+J2 when F0 Δtail ≤ −1.0 or F0 is unavailable (steps 4/5); add J3, J5, J4 (in that order) only when Δtail ≤ −2.0 and Q2-Q4 gates pass. Reason: the plan's preregistered rule, within its stated 13-25 A100-h estimate.
- Q2 Cap: non-terminal runs in our account (`jobinfo -c`; each preflight+train chain counts once, held/queued/running all count) + new runs ≤ 4. Live Cutlass+GRIT as 2 chains → J1+J2 only; as 1 chain → plus J3; as 0 → plus J3, J5. Reason: only rule enforceable from jobinfo without cross-run chaining; matches REMOTE_HANDOFF's cap of 4.
- Q3 Credits: read `showlim -c` and past-job point use from our records; submit a job only if (remaining − hard line) ≥ requested walltime × measured rate summed over all jobs. Rate unreadable → J1+J2 only, and only if `showlim -c` shows remaining above the hard line; output unreadable → submit nothing. Reason: unknown is not zero; no invented rate.
- Q4 RAM: J3/J4 need a measured fact: an IMS job log or provenance under our root showing ≥ 64 GB at ncpus 16, AND a local CPU RSS of one 50K-shard `_CellDataset` (scaled ×11) ≤ 0.5 × that. Otherwise drop J3, J4, and J5 (no value alone). Reason: estimates do not count.
- Q5 Infra: P1a (scorer moves `extra_batch_fields`) approved. P1b approved only if ≤ 10 lines, logs the already-computed primary dev MAE, writes `selected_eval.json` for the primary selection only, and passes `tests/test_ims_v4_submit.py` once; else cut it (cut-list item 1). P1c (required): `--training-workers N` on `family_recipe_run.py` (default 1, so IMS behavior is unchanged), passed to `ExecutionTuning`; the driver now hardcodes 1 spawn worker. Reason: extension/speed infra, pre-approved 11-12; P1c is what makes step 7 legal on Windows.
- Q6 Init transport: `git add -f` s43.pt into the replication branch (J2) and s44.pt into the 500K branch (J5), exp branches only (*.pt is gitignored; no `.gitattributes` edit); pass `--initial-state {code_root}/experiments/<q>/init/s4N.pt`. Reason: the V4 helper `git archive`s the commit, so the file is archive-hashed with no new remote step; scp would add an untested one.
- Q7 Skip 100K-first gate: allowed, with F0 Δtail ≤ −2.0 as the unbiased falsifier. Every IMS verdict is non-strict nomination only (Cutlass/GRIT precedent). Moot if Q2 admits only J1+J2. Reason: saves a weekend; F0 has no selection bias.

## Tonight's ordered steps and STOP rules (verbatim)

## 2. Tonight, strictly ordered (Sonnet executor)
1. Read REMOTE_HANDOFF and the `ims-molgap-workloads` skill. Lane B (below) starts now.
2. Lane A: P1 branch `codex/infra/ims-family-dev-scoring-20261120` from desktop b028886c6; P1a, P1b, P1c; one test run; `infra_budget.py`; `audit` agent; merge back to desktop (no push).
3. P2: create both exp branches from the new desktop tip; import `demol_cin.py` + catalog entry from f7f97e68d (sha256 must equal the s42 file); RML review; `protocol.md` with the section 2 rules and these rulings verbatim; prospective `trajectory.json` per arm plus F0. COMMIT before step 5. STOP if RML shows a closed duplicate → submit nothing.
4. Copy `G:\...\code\gptrans_init.pt`; check file sha 27590c1a and state sha a65034da. Mismatch → skip F0; J1+J2 only (J3-J5 never).
5. F0 on the 5060 (serial; nothing else on the GPU). Already verified (Opus): the scorer has no `num_workers`/`multiprocessing`/`spawn`/`persistent_workers`, so the PyG DataLoader runs in-process with 0 workers; re-grep only if P1a touched the loader. Run under `guard.py --max-handles 20000 --max-ws-gb W`, where W = physical RAM − 6 GB (check it first). The guard log must show peak handles < 20000. Dev check DeMol 0.134635 / GPT-T 0.139440 eV (±1e-4) → then tail once each; record Δtail in protocol.md; add both to the tail leaderboard.
   STOP: dev mismatch → submit nothing (scorer wrong). Guard trip on handles or child processes → kill, no retry, treat as F0 unavailable (= step 4 mismatch). Working-set trip → batch-size-only rerun allowed once. Δtail > −1.0 → NO_TRAIN, submit nothing, go to step 11.
6. P4: J1/J2 recipes (always); J3-J5 only if Δtail ≤ −2.0. DeMol `initialization_sha256` = the Cutlass 500K recipe value f504fa4e. The placeholder is a fixed `torch.zeros(1)` and the kernel checks the state (tensor) sha through `read_frozen_state_artifact`, so the value is model- and torch-version-independent. `checkpoint_every` 512 at 500K. Unique run ids from the plan.
7. P6 local checks, serial on GPU after F0: `read_recipe` + `mode_policy` CPU load for all; GPT-T `--phase preflight --max-steps 20 --training-workers 0` dry run with s43.pt under guard (without P1c, skip it and accept the in-job preflight as J2's only check, at the cost of at most one queue cycle). No DeMol driver run on Windows. DeMol cell RSS (CPU, guard) only if J3 is still in play.
   STOP: GPT-T dry run fails → fix (≤ 3 attempts, then Opus); still failing → drop J2 and J5, and therefore J1 → submit nothing.
8. Lane B results must be in: `jobinfo -c`, `showlim -c`, Cutlass/GRIT preflight state, RAM facts, ogb zip and the 500K dev shards present. Apply Q2-Q4. STOP: any command fails or is unreadable → submit nothing. Cutlass/GRIT preflight failed from a shared driver cause → fix, then re-review.
9. Opus pre-submit review (section 4) of the final commit. Blocker → fix and re-review; 3 failed rounds on one job → drop it (with J1/J2 as a pair).
10. Submit serially in the order J1, J2, J3, J5, J4 (only the admitted set), one `submit_from_windows.py` call each. After each: `jobinfo -c` shows the preflight + held train; log the job ids in `ims_submission.md`; commit. Error → no blind retry; check jobinfo; on a clear pre-queue refusal, fix and re-review; otherwise record UNKNOWN and stop further submits.
11. Write the state files and the morning report (section 5), then shut down.

## F0 result (2026-11-20, local RTX 5060, run after the prospective trajectory commit 86e146bd1)
Scorer: `platforms/local/pcqm_tail_holdout_eval.py` with the extra_batch_fields fix (infra 3169a41c8), under `guard.py` (max handles 20000, max working set 25 GB). One invocation per model, so dev and tail were computed together; dev was checked first against the recorded value and the tail number is trusted only because dev matched.
- Dev 100000:150000: DeMol 0.134635 eV (recorded 0.134635), GPT-T pair_update_norm 0.139440 eV (recorded 0.139440). Both match to 1e-6.
- Tail (tail_holdout_v1, 128,606 rows, once per checkpoint, no selection): DeMol **149.389 meV**, GPT-T **155.491 meV**.
- **Delta_tail = 149.389 - 155.491 = -6.102 meV.** Rule: <= -2.0 admits J1+J2 (and J3-J5 if Q2-Q4 pass). It is larger than the dev gain (-4.805). Single seed each; not strict; nomination only.
- Guard: no trip; peak handles 1,240 and 1,240; peak working set 2.91 and 3.00 GB; no child processes (in-process loader). Evidence: `f0_evidence/`.
- Leaderboard `D:/molgap-artifacts/tail_holdout_master_leaderboard.json` updated (both added to `all` and `top_100k`).
- J3-J5 stay dropped: Q4 has no RAM fact (see admission.md).
