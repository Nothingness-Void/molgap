# S1 full-scale GPT-T + P1 decision

**INCONCLUSIVE.** The seed-42 final EMA scored **86.819209 meV** on
128,606 tail_holdout_v1 rows in one offline pure-2D evaluation. The delta
was **-1.118791 meV** against the four-initialization deterministic GPT-T
mean of 87.938 meV (SD 0.10 meV).

The [pre-registered protocol](protocol.md) funds a second initialization
at delta ≤ −1.5 meV and closes the 3D-at-train family for pure-2D students
at delta > −0.5 meV. This result falls between the gates. A single
initialization leaves the size and reproducibility of the improvement
unresolved. The protocol authorizes no retry or grid.

The report-only equal-weight ensemble of P1 s42 and GPT-T s42 scored
84.738001 meV. The archived GPT-T s42 + s43 ensemble scored 85.349344 meV
on the same rows. The saved predictions had matching row identities and labels.

IMS CPU job 2249229 completed the DFT sidecar with 2.6 s of archive hashing
and 730.9 s of parsing, alignment and shard writing. The 65 shards cover
3,250,000 training rows, including 5 rows masked as invalid. A100 job 2249230
completed 60/60 passes and 190,380 updates. It logged 30,861.659780 s for
the training loop, 510.241486 s for the final pass, and 58.740728 meV final
train MAE. IMS reported 507,296 group points remaining at 15:03 JST on
2026-12-01. The job logs provide phase timings. Full PBS allocation times
are unavailable.

The [retrieval verification](evidence/retrieval_verification.json) binds
77 files to IMS SHA-256 digests and verifies the export against the pass-60
EMA backbone. The readout supplied topology fields only.
The [tail evaluation](evidence/tail_eval.json) and
[gate calculation](evidence/gate_result.json) preserve the checkpoint hash,
exact score, and archived reference identities. Official validation and test
roles were untouched.

RML finalization remains pending. The frozen trajectory references prior
evidence ID pcqm-gptrans-dft-input-p1-20261123, while the predecessor's
published evidence ID is pcqm-gptrans-dft-input-p1-20261128. Finalization
rejected the unresolved reference.
