# What full-scale polar-H training costs on a T4 (speed and memory probe, written before the run)

Question: at batch 1024 on rows [0, 3,250,000) with polar-H nodes, how long do M1 (35 passes), M2 (50) and C1 (20) take
on one T4, and does the batch fit? No accuracy is measured and no weight is kept; nothing is submitted at full scale.

- Data: the fixed 500K train rows with `polar_h_550k.pt`. No development, tail, official valid or test row is used
  (the fixed development sidecar manifest is read for the coverage check only).
- Step: the full trainer's own pieces (`Packed325MStore.build_batch`, `train_325m_tgt.loss_terms`; M1 uses
  `Stage1Task.loss`), FP32, random weights, TF32 off (a T4 has none). A ballast tensor takes the VRAM the full store adds.
- Shapes: every (rows, width) batch of the full schedule (`batch_shapes.json`, 3,174 batches a pass). A pass is the sum
  of measured step times by batch count. A batch that does not fit runs as 2 x 512 (accumulation), reported per shape.
- Modes: `compile` (fast_backbone) and `graph_compile` (static_step, packs built from the store every step).
- Pause and resume: `train_325m_tgt.train` itself (eager, 30,720 rows) for M2 and C1; a compiled reload check for M1.
- Kaggle kaggle2, one dual-T4 kernel, cap 0.66 h. Lane m1 on one card, lane m2c1 on the other.

Limits fixed in advance: pass times are sums of short timed runs (8 steps a shape), not a real pass; data order, host
load and session start differ; FP16 is not measured.

## Full-scale overlay (CPU, local)

`build_polar_h_full.py` built `D:/molgap-artifacts/polar-h-full-prep-20261224/polar_h_3250k.pt` for rows [0, 3,250,000);
`polar_h_stats.json` beside it holds the checks. Rows from 3,250,000 on are not parsed.
