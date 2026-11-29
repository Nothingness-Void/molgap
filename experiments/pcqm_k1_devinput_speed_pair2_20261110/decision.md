# Decision

Date: 2026-11-19 JST. Run `pcqm-k1-devinput-speed-pair2-20261110-s42` (attempt `v1`, Kaggle kaseichou, one kernel, two T4 devices). Outcome: **INFRASTRUCTURE_ONLY**. This is a speed measurement, not scientific evidence.

## Result

Both arms stopped at optimizer step 1562 (two passes), as designed. The stop is a planned pause, not a failure.

| Arm | Device-resident inputs | Wall (s) |
| --- | --- | --- |
| `muon_off` | off | 660.39 |
| `muon_on` | on | 691.41 |

- Epoch-1 and epoch-2 live train and dev metrics match to every printed digit across the arms (epoch 2: train 0.18898, dev 0.22529). The device-resident path computes the same thing. The stop rule "loss mismatch means invalid" did not fire.
- Device-resident inputs were **4.7% slower** (+31.0 s) on this T4 pair. One run, one pair, so the size of the gap carries no error bar.
- No crash and no CUDA error in either arm.

## Decision

Do not change the default. Device-resident inputs give no speed gain on T4. No longer run follows from this.

## Attribution

- Mode: `infra_failure` is not the right label. There is no failure, so the closure fact `failure_mode` stays `null` (speed work).
- Missing discriminator: why the device-resident path is slower (extra copies, memory pressure, or the two devices sharing the host). This run did not time those parts, so the cause stays `insufficient_evidence`.

## Closure status

Formal closure (`draft-closure`, `accept_run.py --closure-input`) is not done. Both fail with `FileNotFoundError` for `runs/<run>/v1/operations/retrieved_outputs/muon_off.json`. The pause files in `D:/molgap-artifacts/retrieved/<run>/v1/version1` have no retrieval map, and the current tools do not make one for a paused run. No hand-written map or closure file was made. The prospective trajectories stay open.

## Terminal closure addendum (2026-11-29 JST)

This addendum closes the two frozen trajectories (`muon_off`, `muon_on`) as INFRASTRUCTURE_ONLY through `legacy-terminal`. It runs no training and reads no label. The text above is unchanged.

- **Strict route still fails.** On 2026-11-29 the run-keyed accept path was tried once more (`accept_run.py --strict --run-id pcqm-k1-devinput-speed-pair2-20261110-s42 --attempt-id v1 --diagnose`). It stopped with `FileNotFoundError: No such file or directory: D:\molgap-artifacts\runs\pcqm-k1-devinput-speed-pair2-20261110-s42\v1\operations\retrieved_outputs\muon_off.json`. A paused retrieval holds `pause_receipt.json`, not `output_manifest.json`. So the closure uses `legacy-terminal`, with no `--trace`.
- **Result, in one sentence:** No speed gain observed on T4 in one concurrent same-kernel pair, no error bar. The arms shared host CPU and PCIe, so times are not solo times. Default stays unchanged. Cause insufficient_evidence. K1 archived 11-18, no follow-up.
- **Facts kept from the files.** Both arms paused at step 1562. Wall 660.39 s (off) and 691.41 s (on): device-resident input 4.7% slower. Train and dev metrics match across arms to every printed digit. Only train and dev shards were opened.
- **Roles.** Official validation, test_dev, test_challenge and `tail_holdout_v1` are untouched. The development role had its metric computed once per arm (dev shard sha256 `f8c0d054d4794ce9a8887e6c1799806d89533f6ed3aeb93f3e838b7319ac842a`), with no selection. The "untouched" basis is the `data_open_provenance.json` shard list, not an access log.
- **Costs.** Preflight wall 67.39 s (off) and 67.43 s (on), measured. Training wall 660.39 s and 691.41 s, measured. Device, queue and CPU time are measurement_missing. Hardware: Tesla T4, one of two T4 devices, arms concurrent. Platform: Kaggle.
- **Siblings.** The off, on and pair (v1) trajectories of this speed question stay ACTIVE on branch `codex/exp/k1-device-input-speed-20261110`. They are not imported here and not closed by this addendum.

Both records: outcome INFRASTRUCTURE_ONLY, no effect, no failure mode, no next action. Reopening needs a new frozen question plus user authority. Records are filed under `rml_closure/<arm>/A001`.

Trace files: the two `canonical_trace.json` files (and their `.context.json`) of the paused arms are not bound to these records. They stay in `D:/molgap-artifacts/retrieved/pcqm-k1-devinput-speed-pair2-20261110-s42/v1/version1/<arm>/`. A bound trace makes the pipeline demand a trace closure, and it refuses one for a same-run pair without a frozen reference (`unreferenced trace cannot discard a frozen reference or same-run binding`). A paused speed run has no such reference, so the records carry no trace. This is custody only, not a comparison.
