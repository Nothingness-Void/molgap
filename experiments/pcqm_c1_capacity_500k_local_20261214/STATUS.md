# Status

PROVED LOCALLY, NOT STARTED. The long 500K run has not been launched. Question and gate: `protocol.md`. Proof numbers: `verification.json`.

- Trajectory: `T-pcqm-c1-capacity-500k-local-20261214-s42` (`rml/trajectory.json`), published before any GPU step. It came from `research_memory plan` (as the sibling full-scale experiment did), not `plan-prospective`: a spec v2 only accepts the registered GPT-T and K1 families with frozen recipes, and this candidate back is not registered.
- Front: `D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt`, sha256 `cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f`.
- Chain proof (12,800 rows, 2 passes per arm): pause and resume, both arms, scorer, memory probe all work.
- Measured at batch 256: big 228 ms/step, peak 4.39 GB allocated / 4.70 GB reserved; control 131 ms/step, 2.35 / 2.47 GB. Projected whole chain about 4.2 h (big 2.65 h, control 1.53 h); allow 15% for sustained load.
- Batch decision: big fits at batch 256 (card used peaked at 6.55 GB with the desktop at about 2.4 GB), so no accumulation by the stated rule. Margin note: desktop apps hold 2.4-3.8 GB of the card; above about 2.9 GB desktop use the 7.6 GB watchdog would stop the run (it resumes from the last pass). Fallback `--accum 2` (both arms, from scratch): big 254 ms/step, 2.47 GB reserved; control 206 ms/step; about 5.0 h.
- Launch (from the worktree root; rerun the same command to resume). `MOLGAP_GPU_FREE_MIB=4500` lets the lock ignore the desktop's own card use; real GPU jobs still block it:

```
MOLGAP_GPU_FREE_MIB=4500 D:/文档/molgap/.venv/Scripts/python.exe platforms/local/gpu_lock.py run --label c1cap500k-local --wait-min 600 -- D:/文档/molgap/.venv/Scripts/python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/pcqm_c1_capacity_500k_local_20261214/train_chain.py -- --root D:/molgap-artifacts/local500k/c1_capacity_500k_s42
```

- On start, record PID and expected finish here. Proof outputs: `D:/molgap-artifacts/local500k/proof_*` (own scratch; delete at closure).
