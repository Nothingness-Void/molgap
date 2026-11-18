# CutlassGT topology operator on RTX 5060

Use 12 fixed batches of 128 PCQM4Mv2 training molecules from the pinned 100K
train view (seed 42). Compare the frozen FP32 CutlassGT at 5a22dc684 with
three variants: reusable batch topology, shared block indices and masks, and
both. Retain model weights, labels, order and precision in every comparison.
Use deterministic CUDA for exact verification. Require bitwise equality of
predictions, normalized loss and parameter gradients. Record synchronized
forward/backward wall time from four rotated blocks. Account for topology
preparation separately and check each graph's cached topology after reshuffling
to determine whether layout changes affect exactness.

The initial exploratory run also attempted BF16. The frozen model's indexed
assignment fails in BF16 on this runtime. FP32 is the existing recipe dtype
and the only precision in the timed acceptance run.

Training rows only. No optimizer updates, checkpoint, or remote run.
One RTX 5060, at most five minutes of accelerator diagnostic work.
