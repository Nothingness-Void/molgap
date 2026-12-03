# SSWL capacity scale-up at 500K: preparation record (not submitted)

[protocol.md](protocol.md) owns the question, the readout rules, the arms and the cost estimate. This page owns the files, the local checks,
the closure-gate layout and the submit and resume steps. Nothing here ran on Kaggle. Candidate stage: only this folder was added.

## Files

| File | Role |
|---|---|
| `models.py` | The accepted SSWL, unchanged except that width, pair width, depth and FFN come from a named config (`small` reproduces 2,063,022 parameters exactly) |
| `run.py` | Loader, whole-step CUDA-graph trainer, optional fp16 (off by default), hold stages, per-T4 arm chains, wall-limit pause, resumable |
| `build.py` | Writes one self-contained `kernel.py` (default fp32, two arms) and `kernel-metadata.json`; refuses a dirty tree; records HEAD and the `kernel.py` SHA-256 in `receipts/`; no network |
| `analyze.py` | Checks 60 passes and identical dev rows, then prints protocol rules 1-4 (dev rows only, fixed endpoints, paired bootstrap) |
| `capacity_check.py`, `capacity_probe.py` | Planning evidence: eval-mode train-vs-dev scores of the saved small checkpoints and of short local probes (never a verdict) |
| `train_fit_check.py` | After retrieval, outside the kernel: pass-60 EMA of each base arm on train rows 0-49,999; feeds only the attribution field of a `STOP` (`analyze.py --train-fit`) |
| `trajectory.json`, `costs/` | One prospective RML record for the one family and its planned cost |
| `train_config.json` | Recipe facts the closure gate and vault read (see "Closure gate") |
| `evidence/` | `capacity_check.json`, `local_probe.json`, `local_timing.json`, `equivalence.json`, `reference_reproduction.json`, `rehearsal_kill_restart.json`; the gate needs at least one `evidence/*.json` |
| `receipts/` | Build receipts and the Kaggle push response, committed after submission |

## Closure gate (`platforms/local/close_experiment_gate.py`)

The previous pair failed here because it had two trajectories in sub-folders and no `train_config.json`. What the gate (and the vault reader
`experiment_ingest.load_experiments`) wants, read from their code:

- One trajectory per experiment, found at `experiments/<q>/rml_finalized/trajectory.json` (or `prospective/rml_finalized/`). The prospective record
  therefore sits at `experiments/<q>/trajectory.json`, so that `rml legacy-terminal` / `terminal-pipeline` finalize into `experiments/<q>/rml_finalized/`. Only one family and one trajectory exist here.
- `decision.md` and at least one `evidence/*.json`.
- A metadata row, made when `evidence/tail_eval.json`, `train_config.json` or `run_spec.json` exists. This experiment has **no** `tail_eval.json`: the kernel and `analyze.py` never read the
  tail; the one offline score per final checkpoint that AGENTS.md allows comes after the verdict and enters no rule. `train_config.json` carries `batch_size`, `passes`, `precision`, `platform`, `learning_rate`, `seed`, `train_rows`.
- The gate requires `batch_size`, `passes`, `precision`, `platform`, `wall_hours` (from the closure costs) and `verdict`. Without a tail file the verdict is not read from one:
  pass `--verdict <decision>` to the gate. `checkpoint_sha256` is required only when a tail file or checkpoint exists, so it is not required here.

## Kernel (one T4x2 slot = two arms, no reference arm)

Terms: an arm is one whole experiment on one T4; the hold stage is a branch inside an arm. The slot is the full T4x2 session.

| Kernel | Account | Arm 1 (T4 #0) | Arm 2 (T4 #1) | Slot wall (fp32, estimated) |
|---|---|---|---|---|
| `a` | this run: `--account nvoid912` (kaggle3); `build.py` defaults to kaggle2 `kaseichou`, which is not used (balance 13.4 h, no margin) | `sswl_m` 60 passes, then stage `sswl_m_hold` (5.2 - 8.2 h) | `sswl_x` 60 passes, then stage `sswl_x_hold` (7.9 - 12.4 h) | 7.9 - 12.4 h; probably crosses the 9.5 h pause (protocol, "Cost, balance") |
| `a --fp16` (optional, not default) | same | arm 1 plus the same-kernel small control `sswl_small` and stage | arm 2 | 4.8 - 7.5 h; needs the control because fp16 is not equivalent |

The reference is the accepted small SSWL (fp32), cited from `experiments/pcqm_ppgn_sswl_500k_20261203` (inputs, hashes and the reproduction check: `evidence/reference_reproduction.json`).
Live quota was not queried (no network in this task): run `platforms/kaggle/check_quota.py --json` before submitting; `build.py --account` moves the kernel (the 500K mirror exists on all three accounts). **This run is submitted with `--account nvoid912`** (kaggle3: its credentials and 500K dataset record are in the machine profile); the default in `build.py` is left unchanged so the reviewed bytes do not drift.
Each worker pauses cleanly after the pass that crosses 9.5 h (under the 12 h cap) and writes `<arm>/PAUSED.json`; every pass writes an atomic per-run checkpoint (about 25 to 130 MB).
The two-GPU launcher, the `Tesla T4` check, `PYTHONHASHSEED=42` and two OMP/MKL threads follow the PPGN/SSWL 500K kernel (`experiments/pcqm_ppgn_sswl_500k_20261203/README.md`, "Precedents followed").
Balance options for arm 2 (resume slot, hold stage on the other T4, fp16, shortening) are in the protocol; none is chosen here.

## Submit (after the Opus pre-submit review; not done)

```powershell
$python = 'D:/文档/molgap/.venv/Scripts/python.exe'
$e = 'experiments/pcqm_sswl_scale_500k_20261203'
& $python $e/build.py <empty-dir-outside-repo>/a a --account nvoid912   # needs a clean, committed tree; prints source_commit and kernel.py SHA-256; --fp16 is the optional fp16 kernel
& $python platforms/local/run.py --profile D:/molgap-machine-profile.json --script platforms/kaggle/push_kernel_with_accelerator.py -- --package <empty-dir-outside-repo>/a --credentials <kaggle3 (nvoid912) key from the machine profile> --accelerator NvidiaTeslaT4 --response-output $e/receipts/push-a.json
```

Provenance is the build receipt (HEAD and `kernel.py` SHA-256) plus the push response; `check-release` needs a registered ExperimentSpec and does not apply to a candidate. Retrieve with
`retrieve_family_outputs.py --kernel owner/slug` (never closes a run), then
`python analyze.py --small-root D:/molgap-artifacts/ppgn-sswl-500k-20261203/retrieved-b [--train-fit <train_fit.json>] <retrieved dir>`; the optional train-fit file comes from
`python train_fit_check.py <500K data root> <retrieved dir> <train_fit.json>` (protocol, "Attribution rule"), and its absence leaves the attribution `pending_train_fit`.
**Resume** a paused kernel: `build.py <dir> a --account nvoid912 --resume-of owner/slug --attempt r2`; `run.py` finds `<arm>/checkpoint.pt` in the mounted output.

## FP32 continuation of kernel A v1

Build the successor locally from the committed worktree.

```powershell
$python = 'D:/文档/molgap/.venv/Scripts/python.exe'
$root = 'D:/molgap-artifacts/sswl-scale-500k-20261203'
& $python platforms/local/run.py --script experiments/pcqm_sswl_scale_500k_20261203/build.py -- "$root/build-b" b
```

`nvoid912/molgap-sswl-scale-500k-1203-b` mounts the existing fixed data and the private
`nvoid912/molgap-sswl-scale-500k-resume-v1` dataset staged at `$root/resume_dataset_v1`.
The dataset keeps files flat for Kaggle. The pinned manifest maps names such as
`sswl_m__checkpoint.pt` back to `sswl_m/checkpoint.pt` under `/kaggle/working`.
The launcher verifies every payload SHA-256 before copying and starts workers after verifying the two T4s.
`sswl_m` starts at pass 34 and `sswl_x` at pass 23. Each finishes pass 60 and runs
passes 41–60 of its hold stage from the pass-40 snapshot. The build receipt is adjacent
to the build directory. The staged dataset and kernel are for Pi's cold audit.

## FP32 finish from kernel B v1

Build locally with `& $python platforms/local/run.py --script experiments/pcqm_sswl_scale_500k_20261203/build.py -- "$root/build-c" c`.
The private `nvoid912/molgap-sswl-scale-500k-resume-v2` payload at `$root/resume_dataset_v2` contains the
pass-51 checkpoint, the pass-40 snapshot, and the 51 committed base predictions and log.
GPU 0 finishes `sswl_x` from pass 52. GPU 1 starts `sswl_x_hold` from the staged snapshot at pass 41.
The launcher seeds both from the SHA-256-pinned payload before starting either worker and serializes their dataset loads.
The hold stage inherits log rows 1–40 from the snapshot and writes predictions for passes 41–60.
It holds the pass-40 LR multiplier (0.283058...) and uses the original seed of 42 plus the zero-based pass index.
Supply both retrieved roots to `analyze.py` in B, C order so the completed X arms supersede B's partial X arm.

## Kernel hash, completion and resume

- **Historical kernel A SHA-256.** The original build normalized CRLF to LF and recorded `d4df7c6059b4a203dd277eb2ead3941675010a7878510d5a1dc5a1ac302c3bde` (fp16: `fe77ea63b81d7a096e00023f08ecaaffd85152aa3b03dba7eb8e2591936fb31a`).
  Joining the raw Git bytes (CRLF kept) gives `45bebbbde4fba245541224d313191ae97decb05963470932ac2c886969fdf928` instead; that is the same source, not a different kernel. The `models.py` and `run.py`
  blobs are identical at `a0c151709`, `24a7e809` and later commits, so the kernel bytes are the same. Check the `build.py` printout, not a hand-made hash.
- **Build output** goes outside the repository (a clean empty directory). Builds B and C put the receipt next to the build directory. Build A writes it into `receipts/`.
- **Completion test.** All four runs (`sswl_m`, `sswl_m_hold`, `sswl_x`, `sswl_x_hold`) have a 60-line `train_log.jsonl` and a `summary.json`. Do not use Kaggle's COMPLETE: a paused kernel also exits 0.
- **Resume guard.** The first log line written after a resume must have a `pass_index` greater than the pass at the pause. If it shows `1`, stop the kernel at once: it is silently retraining from pass 1.
- **After a resume**, give `analyze.py` the resumed kernel's output and any earlier roots with completed arms that it omitted. A leftover `PAUSED.json` does not affect `analyze.py`.

## Local rehearsal (RTX 5060, real code path, fixed 500K shards)

- Equivalence of the engine (`evidence/equivalence.json`, 20,000 rows, 6 passes, small model): the eager reference path equals the accepted runner and the CUDA-graph fp32 path equals the
  eager path, to every printed digit of train and dev MAE. fp16 does not match to 0.5 meV (50,000 rows, 8 passes: -4.0 to +2.3 meV, +1.8 at pass 8; a DropPath-stream change alone: -10.8 to +6.9 meV),
  so fp16 ships with a same-kernel control (protocol, difference 4).
- Speed, local seconds per pass at 20,000 train + 20,000 dev rows (`evidence/local_timing.json`): small eager 5.12, graph 4.31, fp16 graph 2.73 (1.88x); m (pair 32) graph 7.92, fp16 graph 4.57; x eager 12.69, graph 12.01, fp16 graph 5.98 (2.12x).
  The graph alone gains 1.06-1.19x (the GPU is the limit, not the host); fp16 is the only large lever, and `torch.compile` could not be tried because Triton is not installed on this Windows machine.
  The repository's DeMol host-bound gains (graphs 2.26x) do not carry over: SSWL pair tensors keep a 5060 busy.
- Kill and restart (`evidence/rehearsal_kill_restart.json`, rerun for the default fp32 layout): four runs (two arms, each base plus hold stage), 6 passes, 2,048-row view, the real two-chain layout run as two
  workers sharing the one local GPU (`--local-split`). The whole process tree was hard-killed after pass 5 of `sswl_m` (inside the last third of a base run) and restarted with the same command: `sswl_m` resumed at pass 6,
  `sswl_x` at pass 4, and every run ended with 0.0 eV difference in per-pass dev MAE and in pass-6 dev predictions against a single-process run. Each worker keeps its own run directories and atomic checkpoints.
- Full-data load: 500,000 train and 50,000 dev rows verified by manifest and shard hashes, 346 MiB resident per GPU, 4.6 s. Peak memory for one fwd/bwd of batch 128 at the largest padded size (20 nodes):
  x 1,867 MiB fp32 (m 1,026 MiB and x 1,363 MiB under fp16). The T4 has 16 GB; batch size and DropPath are unchanged for every arm, so no arm-internal difference was needed.
- Reference reproduction: the new `models.py` in config `small` reloads the accepted EMA weights and reproduces dev MAE 121.0474 / 115.3348 meV (`evidence/capacity_check.json`).
- Not verifiable locally: two physical T4s (the parent's two-T4 check fails fast here), any T4 speed, and a wall-limit pause (the pause code is the PPGN/SSWL kernel's, unchanged).
- Planning evidence on the small model (`evidence/capacity_check.json`, `evidence/local_probe.json`): see protocol, "Evidence review".

## Open risks

1. fp16 fails the repository's 0.5 meV equivalence bar in short local runs (protocol, difference 4), so it is off by default and needs the same-kernel control. The default path is fp32, the reference's mode; the graph is only 1.06 - 1.19x faster.
   A full 60-pass reproduction of the reference on a T4 was not run.
2. T4 wall time is extrapolated, not measured. The T4-to-local ratio was taken from the small model only; a wider model may be more compute-bound on a T4 (the high estimate).
   The two arms are unbalanced (arm 2 about 1.5x arm 1) and arm 2 probably meets the 9.5 h pause.
3. One seed, one LR for all sizes. A bigger model at LR 0.001 may train worse for a reason unrelated to capacity.
4. The 500K data hold 10 shards; the loader fails loudly if an atom value exceeds the smaller embedding, and the same loader passed in the PPGN/SSWL 500K run.
5. GPT-T references are not schedule- or precision-matched (fp16 engine, B128, single seed); they are context for rule 3 only.


## Build receipts (rehearsal builds from a clean tree; not pushed)

| Kernel | `kernel.py` SHA-256 | Source commit |
|---|---|---|
| `a` (fp32, default, two arms) | `d4df7c6059b4a203dd277eb2ead3941675010a7878510d5a1dc5a1ac302c3bde` | `24a7e809bdd9d1348ebcbf269efec12bfd9ef607` |
| `a --fp16` (optional, adds the small control) | `fe77ea63b81d7a096e00023f08ecaaffd85152aa3b03dba7eb8e2591936fb31a` | `24a7e809bdd9d1348ebcbf269efec12bfd9ef607` |

A dirty tree is refused ("Commit every change first"). The assembled default `kernel.py` ran under `--local-split` (4 runs, 3 passes, 2,048 rows, `amp: false`) with its pinned chains.
Rebuild from the final reviewed commit before any push: any later commit changes the source commit (the prospective record names the commit that carried the redesigned files).
