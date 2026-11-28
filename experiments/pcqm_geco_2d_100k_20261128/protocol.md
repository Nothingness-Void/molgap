# GECO 2D at 100K

Frozen for the 2026-11-28 seed-42 screen. Desktop-owned Track B uses one T4 per arm in the same Kaggle job on `nothingnessvoid`.

## Comparison

- `pair_update_norm` runs BondLocal+PairNorm GPTrans-T from the pinned `gptrans.pt`.
- `geco_2d` runs the standalone FP32 model initialized by the shared trainer from seed 42. At about 6.45M parameters, it is roughly 10% larger than the reference protocol's 5,871,201-parameter control. Parameter count and initialization differ, so interpret the result as a comparison of the complete backbones.

Both arms inherit the same recipe and fixed 100K train and 50K internal development split, 60 passes, 46,860 updates, batch size 128, normalized-gap L1, and EMA 0.999 selection. Training and internal development are the authorized roles. The allocation ceiling is 18,000 seconds and 10 T4-hours, with 180 seconds reserved for cleanup.

## Candidate

The model uses OGB atom9 and bond3 features from 2D topology. Two rounds of edge-labeled 1-WL determine the sequence groups. Exact canonical tie-breaking fixes the ordered labeled graph even when symmetric atoms admit several equivalent permutations.

Eight 256-wide blocks combine 1-hop bond-biased mean and sum aggregation with a depthwise 1D convolution whose kernel is an MLP of signed relative offsets. A fixed offset normalization of 16 keeps the kernel independent of the batch padding length. Each block uses three multiplicative factors and a pre-normalized SwiGLU residual. The readout concatenates masked mean, 0.1-scaled sum, and max before the scalar head. The model consumes no SMILES or geometry and uses neither softmax attention nor iterative bond-state updates.

## Decision gate

Compare selected EMA 0.999 development MAE on aligned rows. Report candidate minus same-job control in meV and the 95% interval from 2,000 paired row-bootstrap draws. Nomination requires an effect of at most −4.6 meV and an interval upper bound below zero after acceptance of the matched run. Record a missed gate if either condition fails. An incomplete or mismatched comparison is inconclusive. Report observed wall time for each arm. Replication, ablation, and scale-up require a separate decision.
