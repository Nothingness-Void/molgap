# PPGN and SSWL 500K pairs: preparation record (not submitted)

[protocol.md](protocol.md) owns the question, rules and cost. This page owns the files, kernels, local checks
and the submit and resume steps. Nothing here ran on Kaggle.

## Files

| File | Role |
|---|---|
| `models.py` | The 100K PPGN and SSWL models, unchanged except renamed constants |
| `run.py` | One loader and trainer for both families; six arms; resumable; wall-limit pause |
| `build.py` | Writes one self-contained `kernel.py` and `kernel-metadata.json` per kernel; refuses a dirty tree; records HEAD and the `kernel.py` SHA-256 in `receipts/`; no network |
| `analyze.py` | Checks 60 passes, summaries and identical dev rows, then prints the protocol's rule 1-4 labels (dev rows only, fixed endpoints) |
| `ppgn/`, `sswl/` | One prospective `trajectory.json` and `costs/` per family (RML reads only that file name) |
| `receipts/` | Build receipts and Kaggle push responses, committed after submission |

## Kernels (two T4x2 sessions, 5x extrapolation from the accepted 100K T4 passes)

| Kernel | Default account | GPU 0 chain | GPU 1 chain | Session wall |
|---|---|---|---|---|
| `a` PPGN | kaggle1 `nothingnessvoid` | `ppgn_matmul` 4.67 h, `ppgn_matmul_hold` 1.56 h | `ppgn_separable` 3.88 h | 6.2 h |
| `b` SSWL | kaggle2 `kaseichou` | `sswl_dual` 2.88 h, `sswl_dual_hold` 0.96 h | `sswl_single` 2.70 h | 3.8 h |

Billed 10.1 h at the 5x figures, about 8.9 h if dev evaluation does not grow with rows (target 9-10 h).
Kaggle bills the whole 2xT4 session ([quickstart](../../docs/operations/EXPERIMENT_QUICKSTART.md), Kaggle quota).
Each worker pauses cleanly after the pass that crosses 9.5 h (under the 12 h cap) and writes `<arm>/PAUSED.json`;
every pass writes an atomic per-arm checkpoint (about 40 MB). Live quota was not queried (no network in this task):
run `platforms/kaggle/check_quota.py --json` read-only before submitting; `build.py --account` moves a kernel
if an account is short (the 500K mirror exists on all three accounts). Local RTX 5060 timing at 50K train rows:
matmul 20.9 s, separable 17.9 s, dual 13.3 s, single 12.1 s per pass (with 50K dev rows), so the 5x figures are an
upper bound. The accelerator `NvidiaTeslaT4` gives the T4x2 session (as in the Stage 1B 500K branch).

### Precedents followed, and differences

- Followed, from `codex/exp/stage1b-matched-500k-20261202` (`launch.py`) and
  `experiments/pcqm_gptrans_pair_norm_100k/run_candidates.py`: the parent process checks that the machine has exactly two
  `Tesla T4` GPUs (`nvidia-smi`), starts one worker per GPU through `CUDA_VISIBLE_DEVICES`, sets `PYTHONHASHSEED=42` and
  two OMP/MKL threads, polls both, and terminates the other worker and fails if one fails. The worker is the same
  script re-invoked with its arm chain. Output goes to one directory with one subdirectory per arm. Direct push is
  the repository's existing route for standalone kernels; the registered `submit_workflow.py` path takes only K1 and
  GPTrans addons (quickstart, "Storage, addons and tests"), and the user agreed on 2026-12-03 to direct push.
- Different: a worker runs a chain of arms (the hold arm continues its base arm) instead of one arm; a worker that
  hits the wall limit exits 0 with `<arm>/PAUSED.json` (the precedents describe no pause), and the resume kernel reads the
  old kernel's output; no embedded source archive, because the kernel is one assembled script (as in the 100K SSWL
  build) and the build receipt carries the commit and `kernel.py` SHA-256 instead.
- Other dual-GPU text in the repository: `docs/operations/EXPERIMENT_RUNNER.md` (`platform.device_count`),
  `docs/operations/GPTRANS_EXECUTION.md` (T4x2 local-bond run), `docs/operations/EXPERIMENT_SPEC.md`.

## Submit (after the Opus pre-submit review; not done)

```powershell
$python = 'D:/文档/molgap/.venv/Scripts/python.exe'
$e = 'experiments/pcqm_ppgn_sswl_500k_20261203'
& $python $e/build.py <empty-dir>/a a     # needs a clean, committed tree; prints source_commit and kernel.py SHA-256
& $python platforms/local/run.py --profile D:/molgap-machine-profile.json --script platforms/kaggle/push_kernel_with_accelerator.py -- --package <empty-dir>/a --credentials <kaggle1 key> --accelerator NvidiaTeslaT4 --response-output $e/receipts/push-a.json
```

Repeat for `b`. This is the repository's existing direct-push command (the PPGN and SSWL 100K screens
used it); the registered `submit_workflow.py` route covers only the K1 and GPTrans families. User agreed to direct push on 2026-12-03. Its
`--release-report` option takes a `check-release` report that needs a registered ExperimentSpec, so it cannot
apply here. Provenance is instead the build receipt (HEAD and `kernel.py` SHA-256) plus the push response.
Commit the receipts after submitting. Retrieve with `retrieve_family_outputs.py --kernel owner/slug` (status,
then download; it never closes a run), then `python analyze.py <retrieved dirs>`.

**Resume** a paused or failed kernel (`PAUSED.json` or a partial output): `build.py <dir> <k> --resume-of owner/slug --attempt r2`
writes `...-r2` (any suffix) with the old kernel as a source; `run.py` finds `<arm>/checkpoint.pt` in the mounted output
and continues. Resumed runs match uninterrupted ones exactly.

## Local rehearsal (RTX 5060, real code path, fixed 500K shards)

- Six arms, 6 passes, 2,048-row view, no data-loader workers: all finite, parameter counts 2,252,033 / 2,252,033 /
  2,063,022 / 2,063,094 as at 100K, hold arms branch at pass 4 of 6.
- Dual-process split (parent plus four workers sharing the one local GPU, because only one GPU exists here):
  the whole process tree was hard-killed inside a base arm's last third and restarted; every arm ended with 0.0 eV
  difference in per-pass dev MAE and in pass-6 dev predictions against the single-process run.
  Each worker keeps its own arm directories and atomic checkpoints; none is shared.
- Pause consistency: with a 0 s wall limit each worker paused after pass 1 of its first arm (`PAUSED.json` in four
  arm directories, parent exit 0); the next run finished all six arms and again matched the single-process run exactly.
- Not verifiable locally: two physical T4s. The parent's two-T4 check fails fast on this machine (checked). On the
  two T4s each worker sees one device, as in the rehearsal, so numerics should match a single T4; this is not measured.
- Assembled `kernel.py` for kernel `b` ran under `--local-split` with its pinned chains and finished (10 pass lines: dual 4, hold 2, single 4).
- Full-data load: 500,000 train and 50,000 dev rows verified by manifest and shard hashes, 346 MiB resident per
  GPU, 5 s to load; largest padded size 20 nodes. Peak memory at that size for batch 128: 1,375 MiB (PPGN matmul),
  941 MiB (SSWL). The 100K runs peaked near 981 MiB.
- 100K invariance checks (permutation and padding) were not re-run: the models are unchanged.

## Open risks

1. A different 500K train view changes nothing for PPGN atom features, but the loader fails loudly if any atom
   value exceeds the smaller embedding of the arms in a kernel (SSWL's second feature has 4 values, PPGN's 5).
   Full load passed locally, so this should not trigger.
2. Candidate and control run at the same time in one session, but PPGN and SSWL run in different sessions; compare by passes, not wall time. Two workers share one CPU host, so pass times can differ slightly from single-GPU runs.
3. GPT-T references are not architecture- or schedule-matched; they give context only.
4. Single seed.
