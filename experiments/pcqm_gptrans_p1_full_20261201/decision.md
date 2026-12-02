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

RML closure is complete (`legacy-terminal` then `terminal-pipeline`, trajectory
`TB-pcqm-gptrans-p1-full-20261201-s42`, evidence ID `pcqm-gptrans-p1-full-20261201`).
The terminal binds checkpoint SHA-256 `1cfc3f5f…3fd3d2`, B1024, 60 passes, TF32,
IMS A100, and the `INCONCLUSIVE` outcome. Measured costs are 30,861.66 s of A100
training-loop time (8.57 h) and 733.5 s of CPU sidecar time (12.2 min); queue and
PBS allocation times stay `measurement_missing`. The single initialization has no
CI, so `effect_meV` is null in the closure facts; the delta is in
`evidence/gate_result.json`.

Erratum (2026-12-02): before closure, the unpublished prospective file named
`pcqm-gptrans-dft-input-p1-20261123` (the family ID) as prior evidence in two places.
It now names the published evidence ID `pcqm-gptrans-dft-input-p1-20261128`. The file
also pointed `expected_native_cost_ref` at `protocol.md` instead of a cost event;
it now names a planned cost event with all measurements missing. No hypothesis, gate,
falsifier or decision field changed.
