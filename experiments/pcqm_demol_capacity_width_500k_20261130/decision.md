# Width capacity decision pending strict acceptance

The retrieved version 2 development data favor retaining the control. W=192 increased pass-60 Gap MAE by 2.095992 meV (candidate minus control, paired 95% CI 1.520074 to 2.674782 meV, 2,000 draws across 50,000 development rows). Candidate give-back was 1.427129 meV and exceeded the 1.0 meV limit. The observed comparison misses the replication gate.

| Arm | Best EMA MAE (meV) | Pass-60 EMA MAE (meV) | Process wall (h) | Updates/s |
| --- | ---: | ---: | ---: | ---: |
| L=8 control | 97.706378 at pass 44 | 98.380432 | 2.778470 | 5.854542 |
| W=192 | 99.049300 at pass 38 | 100.476429 | 4.182122 | 3.889572 |

Both arms reached 60 passes, 58,560 updates and 29,982,720 presentations on the declared 500,000-row training split. The pair's process wall was 4.300183 h. The candidate gave back more development accuracy than the control and ran at lower throughput. Mechanism attribution remains insufficient_evidence. The protocol excludes tail holdout, official validation and test roles. [Pass-60 analysis](fixed_endpoint_analysis.json) records the version 2 prediction hashes and aligned-row results.

Strict acceptance and RML closure remain pending. Kaggle returned an invalid dataset source for version 1 and the journal is SUBMIT_UNKNOWN. The completed version 2 uses the Kaggle2 fixed-data mirror recorded in commit 92e0bd402 and its launcher differs from the frozen version 1 launcher. Both strict reconciliation and receipt-bound retrieval require an exact physical launch binding. The version 2 artifacts were retrieved by physical version and their declared output hashes checked.

## Correction, 2026-12-25: final

**STOP: keep the control widths (W=144).** The strict acceptance named above no longer exists (last version: tag `strict-route-final`) and is not needed for a 500K screen. Both arms finished 60 passes. The two pass-60 prediction files still match the hashes in [the analysis](fixed_endpoint_analysis.json); their 50,000 rows align, are finite and give the same difference again (+2.096 meV). One seed. The full run record stays on `codex/exp/demol-capacity-500k-kaggle-20261130`; no RML record is added.
