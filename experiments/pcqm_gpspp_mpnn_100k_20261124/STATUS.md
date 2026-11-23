# Status

PREPARING, 2026-11-24 JST. Not submitted. Run `pcqm-gpspp-mpnn-100k-20261124-s42` (`v1`),
kaggle1 (`nothingnessvoid`), T4x2 one arm per card. Gates and bands: `protocol.md`.

## Local checks (RTX 5060, shared with other desktop programs, deterministic FP32, workers 0)

Timing is noisy: the same code ran 0.16-0.37 s/step across repeats. Medians of per-step
times are used below. Data: real fixed-100K train rows only, no development labels.

| Check | Result |
|---|---|
| Catalog | `gpspp_mpnn/1` runnable=true, registered for `gptrans_t/2` |
| Parameters, control `pair_update_norm` | 5,871,201 |
| Parameters, `gpspp_mpnn` (`d_n` 192) | 5,819,425 (-0.88%) |
| Step time, candidate / control (3 pairs, 220 steps each) | 0.486, 0.484, 0.485; limit 1.25 |
| RWSE16 overhead (in-process A/B, 12 repeats, real vs zero stub) | mean +4.3%, median +3.5%, min-based +4.7%; earlier runs on a busier machine gave -0.7% and +7.2%. Kept: the quiet-run values are under the 5% limit. The layout-based version (no host sync) replaced the first one. |
| 200-step train stability (constant lr 1e-3, batch 128, clip 1.0) | train L1 (normalized) mean of first 20 steps 0.733, last 20 steps 0.364; no NaN. Control: 0.833 to 0.357. Not a tuning run. |

Peak GPU memory: candidate 681 MB, control 1,023 MB.

Deviation recorded: the plan expected a control near 5.25-5.28M parameters; the built
control has 5,871,201, so `d_n` is 192, not 176-184 (see `protocol.md`).
