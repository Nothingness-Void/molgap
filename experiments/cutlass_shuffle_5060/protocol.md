# CutlassGT shuffled FP32 execution

Mechanism: produce only the damped Laplacian inverse diagonal in the existing
CPU batch-preparation hook, from the actual shuffled batch and identical padded
shape. The accelerator uses the same FP32 random-walk recurrence in the same
shape. Drop the GPU-to-CPU transfer of dense matrices and GPU scalar reads in
the prepared path. Preserve the original direct forward for unprepared inputs.

Compare the frozen model and prepared path serially on one RTX 5060. Use the
accepted 100K train view only, BS128, deterministic FP32, TF32 off, seed42 and
the same FamilyLoaders, FamilyKernel (optimizer and EMA included), schedule,
CPU thread count and actual sampler orders. Check the prepared feature tensor,
predictions and gradients exactly, then check live/EMA/optimizer state at the
end of each timed shuffled prefix. Time from fetching the next CPU batch
through the last synchronized update, after warmup. No development or
holdout access. This is a bounded execution diagnostic without a model MAE
decision. Initial budget is five local minutes.

Timed sessions use two full shuffled passes, one model at a time, with atomic
checkpoints and final EMA. Two K1 single-forward references use AdamW and Muon
in separate serial sessions with the same sampler, train data and batch size.
These are throughput comparators. Expanded session budget: 15 local minutes.

The first order is original CutlassGT, prepared CutlassGT, K1 AdamW, then
K1 Muon. PyG lazily populates a process-local graph cache during the first
pass. Repeat the two CutlassGT variants with that graph cache prefilled and
reverse their order. Use this matched warm-input pair for the operator gain.
Keep the initial serial comparison as the K1 systems comparison and retain
each trial's complete state hashes.
