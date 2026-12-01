# Pre-registration supplement (written 2026-12-01 21:xx JST, before the job finishes and before any DeMol tail read)

Job 2260602 (r3) was at pass 31/60 when this was written. Nothing below uses DeMol predictions. It does not change the frozen rule in `protocol.md`; it only fixes ambiguity and labels outcomes in advance.

## Primary decision (unchanged)
Equal-weight `DeMol pass-60 primary EMA s42 + GPT-T s42` vs `GPT-T s42 + s43` (85.349343717 meV, reproduced from saved predictions to 1e-5 meV). 2,000 paired row bootstraps, `default_rng(42)`, scorer `fusion_score.py`.
KEEP iff `Delta <= -1.0 meV` and the upper end of the two-sided 95% percentile interval (97.5th percentile) `< 0`. Otherwise NULL. Clarification: "95% upper bound" means that 97.5th percentile (the stricter reading). No other weights (not 40/60) and no other pairing may decide the outcome.

## Report-only items (same single tail read, never used to select)
DeMol single-model tail MAE; per-row error correlation with GPT-T s42; three-member equal-weight `DeMol + s42 + s43`; `P1 s42 + DeMol`; DeMol vs GPT-T single mean 87.938 meV.

## Single-model reading bands (decide the next step only, never KEEP/NULL)
good <= 88.0 meV; middle 88.0-92.0; poor > 92.0.

## Attribution label
A NULL or poor result is written as "NULL confounded by recipe" (BF16, batch 512, lr 0.002, EMA 0.996 were never aligned at 500K; the 500K FP16 alignment already showed +0.73 meV best / +0.36 meV pass-60 from batch and precision alone, and the FP32 +-0.5 meV equivalence gate was dropped here). It must not be written as "full-scale DeMol family is ineffective".

## Prior used for expectation
The relevant 500K cross-family result is DeMol x GPT-T eight-pair mean 101.766 vs best same-family pair 101.958 (gain 0.192 meV), not the 101.434 member comparison. Rough prior that KEEP occurs: 30-40% (Opus C estimate, not measured).

## Branches after the result
good+KEEP: close KEEP; official-valid read and second seed are user decisions (default no). good+NULL: close "strong single, weak complement", stop the cross-family line. middle: NULL close, stay idle. poor: close full BF16 DeMol with the recipe label; an FP32 rerun (~88 A100 h, ~6,700 points) needs separate approval. Incomplete or row identity mismatch: INCONCLUSIVE, resume the same run only.

## Rules kept
Partial learning curves never stop the run or pick a snapshot. Tail is read once, on the pass-60 primary EMA only. No official valid/test read.

## Dry run (no DeMol data)
`fusion_score.py` with the GPT-T P1 s42 predictions as stand-in candidate gives ensemble 84.738 meV, Delta -0.611 meV, CI [-0.789, -0.441], single 86.819, error corr 0.900. These match the recorded P1 gate result.
