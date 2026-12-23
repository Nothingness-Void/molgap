# Whole-step CUDA graph for M2 pretraining, C1 finetune and half front (infrastructure measurement, 2026-12-23)

New code only; owners' experiments and `src/molgap/` are unchanged. `python <script> --help` owns the flags;
`protocol.md` owns the adoption rule (fixed before the T4 run).

- `static_step.py`: padded static step shared by the three stages, GPU-resident batch packs, CUDA graph capture.
- `verify_cpu.py`: float64 loss and gradient check against the owners' code (`verify_cpu.json`).
- `t4.py`, `lane_*.json`, `pair*.json`: the two Kaggle dual-T4 runs (timing, dropout, parity, one full pass).
- `score.py`: net time over the schedule from the retrieved outputs; `decision.md` owns the numbers.
