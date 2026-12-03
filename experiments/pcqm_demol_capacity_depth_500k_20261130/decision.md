# Depth capacity decision

Retain L=8. L=12 improved pass-60 development Gap MAE by 0.979383 meV (candidate minus control, paired 95% CI −1.504737 to −0.484825 meV, 2,000 draws across 50,000 development rows). Candidate give-back was 0.719227 meV. The improvement missed the 2.5 meV replication gate. Outcome: `POSITIVE_BELOW_GATE`.

| Arm | Best EMA MAE (meV) | Pass-60 EMA MAE (meV) | Process wall (h) | Updates/s |
| --- | ---: | ---: | ---: | ---: |
| L=8 | 98.135740 at pass 39 | 99.155881 | 2.809864 | 5.789129 |
| L=12 | 97.457275 at pass 42 | 98.176502 | 4.160404 | 3.909876 |

Both arms completed 60 passes, 58,560 updates and 29,982,720 presentations over the 500,000-row training split. The pair's process wall was 4.281996 h. The native arm wall increase and reduced throughput accompany a sub-gate gain. Both traces gave back accuracy after their best development pass. The paired interval describes development-row variation at seed 42. Mechanism attribution remains insufficient_evidence because changing block count also changed parameter count and compute per update.

The run used the fixed training and development roles. The protocol excludes tail holdout, official validation and test roles. [Pass-60 analysis](audit_closure/fixed_endpoint_analysis.json) records the exact version 1 prediction hashes and aligned-row results. The generated closure draft's effect uses best-checkpoint predictions. The reviewed closure leaves the RML effect field empty so that it does not substitute that comparison for the protocol's pass-60 result.
