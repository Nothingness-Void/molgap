# C1 source dropout at 500K (frozen 2026-12-22, before any result)

TGT drops whole source atoms (rate 0.3) and uses no attention-element dropout; our back end does the reverse (0.1).
One arm: the C1 finetune only, stored 35-pass front (seed 42), stored M2 init, local RTX 5060. No parameters, same steps.
Control: the stored front-short35 C1. score.py on dev rows [501000,550000): delta <= -1.0 meV with 95 % upper < 0 ->
replicate with a second seed; delta > -0.4 -> drop; else not resolved (no claim). Limits: one seed; dropout is not applied
in M2 pretraining, so a null does not speak for TGT's full recipe. The paper's own ablation is about -0.4 meV.

## Amendment 2026-12-22, before any dev number of the first arm was read
The first arm (local job 1222-204130, out .../c1-source-dropout-20261222/s42) hooked every GPTrans attention in training
mode, and C1 training keeps the frozen front in train mode. It therefore changed the front's dropout too; it answers
"source dropout on front and back together", not the registered question, and is reported as such only.
The registered arm is the corrected one (hook restricted to back-end modules), out .../s42_back, same rule, same control.
First arm result (front and back together, not the registered question): 93.79 vs 91.49 meV, +2.30, CI [+0.96, +3.53].
