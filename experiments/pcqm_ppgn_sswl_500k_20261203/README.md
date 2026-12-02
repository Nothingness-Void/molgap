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

## Kernels (one T4 session each, 5x extrapolation from the accepted 100K T4 passes)

| Kernel | Default account | Arms | Estimated T4 wall |
|---|---|---|---|
| `a` | kaggle1 `nothingnessvoid` | `ppgn_matmul` 60 passes, `ppgn_matmul_hold` passes 41-60 | 4.67 + 1.56 = 6.2 h |
| `b` | kaggle3 `nvoid912` | `ppgn_separable` | 3.9 h |
| `c` | kaggle2 `kaseichou` | `sswl_dual`, `sswl_dual_hold`, `sswl_single` | 2.88 + 0.96 + 2.70 = 6.5 h |

Total 16.6 T4-hours; the dev evaluation does not grow with rows, so the true figure is nearer 14.7 h. The runner
pauses cleanly after the pass that crosses 9.5 h, under the 12 h Kaggle session cap, and every pass writes an
atomic checkpoint (about 40 MB). Live quota was not queried (no network in this task; no local record of
remaining hours). Run `platforms/kaggle/check_quota.py --json` read-only before submitting and move a kernel
with `build.py --account` if an account is short (the 500K dataset mirror exists on all three accounts).
Hold arms must stay in their base arm's kernel. Local RTX 5060 timing at 50K train rows: matmul 20.9 s,
separable 17.9 s, dual 13.3 s, single 12.1 s per pass (including 50K dev rows), consistent with the 5x figures
being an upper bound.

## Submit (after the Opus pre-submit review; not done)

```powershell
$python = 'D:/文档/molgap/.venv/Scripts/python.exe'
$e = 'experiments/pcqm_ppgn_sswl_500k_20261203'
& $python $e/build.py <empty-dir>/a a     # needs a clean, committed tree; prints source_commit and kernel.py SHA-256
& $python platforms/local/run.py --profile D:/molgap-machine-profile.json --script platforms/kaggle/push_kernel_with_accelerator.py -- --package <empty-dir>/a --credentials <kaggle1 key> --accelerator NvidiaTeslaT4 --response-output $e/receipts/push-a.json
```

Repeat for `b` and `c`. This is the repository's existing direct-push command (the PPGN and SSWL 100K screens
used it); the registered `submit_workflow.py` route covers only the K1 and GPTrans families. Its
`--release-report` option takes a `check-release` report that needs a registered ExperimentSpec, so it cannot
apply here. Provenance is instead the build receipt (HEAD and `kernel.py` SHA-256) plus the push response.
Commit the receipts after submitting. Retrieve with `retrieve_family_outputs.py --kernel owner/slug` (status,
then download; it never closes a run), then `python analyze.py <retrieved dirs>`.

**Resume** a paused or failed kernel (`PAUSED.json` or a partial output): `build.py <dir> <k> --resume-of owner/slug --attempt r2`
writes `...-r2` (any suffix) with the old kernel as a source; `run.py` finds `<arm>/checkpoint.pt` in the mounted output
and continues. Resumed runs match uninterrupted ones exactly.

## Local rehearsal (RTX 5060, real code path, fixed 500K shards)

- Six arms, 6 passes, 2,048-row view, `training_workers` not used (no data loader workers): all finite,
  parameter counts 2,252,033 / 2,252,033 / 2,063,022 / 2,063,094 as at 100K, hold arms branch at pass 4.
- Interruption: killed inside the last third, restarted; all four checked arms ended with 0.0 eV difference
  in per-pass dev MAE and in pass-6 dev predictions against the uninterrupted run.
- Wall-limit pause plus cross-directory resume on the assembled `kernel.py` (kernel `c`): paused after pass 1,
  resumed from the old output directory, finished all arms with six passes each.
- Full-data load: 500,000 train and 50,000 dev rows verified by manifest and shard hashes, 346 MiB resident on
  the GPU, 5 s to load; largest padded size is 20 nodes. Peak memory at that size for batch 128: 1,375 MiB
  (PPGN matmul), 941 MiB (SSWL). The earlier 100K runs peaked near 981 MiB.
- 100K invariance checks (permutation and padding) were not re-run: the models are unchanged.

## Open risks

1. A different 500K train view changes nothing for PPGN atom features, but the loader fails loudly if any atom
   value exceeds the smaller embedding of the arms in a kernel (SSWL's second feature has 4 values, PPGN's 5).
   Full load passed locally, so this should not trigger.
2. The kernels run in different sessions and accounts; pairs are compared by passes, not by wall time.
3. GPT-T references are not architecture- or schedule-matched; they give context only.
4. Single seed.
