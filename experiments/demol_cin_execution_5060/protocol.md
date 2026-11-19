# DeMol-CIN FP32 execution diagnostic

Local RTX 5060 only, one model at a time. Use the DeMol-CIN model frozen
at `e7fd6d378`; do not touch its Kaggle source package or checkpoint.
Read only train rows 0-99999 from pinned `pcqm_fixed_100k_v1`. Scratch
updates use the shared FamilyKernel, FamilyLoaders, seed-42 pass shuffle,
physical BS128, FP32/TF32 off, AdamW and both original EMA decays.
Start each trial from the same recipe initialization, not a remote
checkpoint. No development, protected roles, or new accuracy run.

First profile the original on real batches: collation, prepare/transfer,
forward, scatter means, linear projections, backward and update. Then test
two changes separately: reuse unchanged FP32 incidence denominators across
blocks, and project each ring before membership gather. Reject a change
if observed predictions, gradients, optimizer, model, or EMA state differ.
Time only exact paths, with paired forward/reverse serial trials. Separate
initial dataset/materialization cost, first-update startup and warmed
end-to-end update time. Do not infer remote throughput from this host.

The scheduling reference is [Fomina et al., section 3](https://arxiv.org/html/2605.31500).
This run measures its own FP32 sum/mean workload rather than extrapolating
from the paper's hardware or reduction benchmark.
