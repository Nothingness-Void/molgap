# Decision

## Incomplete terminal decision

Run `pcqm-demol-droppath-500k-20261126-s42` used unaccelerated standard DeMol-CIN. Kaggle kernel `nothingnessvoid/molgap-demol-droppath-500k-20261126-s42` used two of the three preregistered 9.5-hour allocations in v1 and v2.

- `droppath010` (candidate, DropPath 0.10): The v2 worker exited with signal 9 (SIGKILL) after 8,804.83 s wall time, including 7,376.27 s of training. The last checkpoint recorded 640 optimizer steps, 81,920 presentations, and 0 completed passes. The cause of SIGKILL is unrecorded in `train.log`.
- `no_droppath` (reference, DropPath 0.00): v2 paused cleanly at the 9.5-hour allocation limit with 106,032 optimizer steps, 13,572,096 presentations, and 27 completed passes. Main dev EMA MAE was 0.101218 eV. Auxiliary dev EMA MAE at decay 0.9999 was 0.100876 eV.

At approximately 15 minutes per pass, the candidate needs about 15 hours to reach 60 passes. The single remaining 9.5-hour allocation cannot complete both arms at the observed cadence with the unchanged configuration. The user abandoned the run without resubmission. The paired scientific result is incomplete (`INSUFFICIENT_EVIDENCE`).

