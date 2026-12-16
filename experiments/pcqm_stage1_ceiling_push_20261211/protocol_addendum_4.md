# Addendum 4: measuring the ceiling from replicate molecules (report only; written before the measurement)

Rows [0, 3,250,000) only (the packed store excludes the tail; the SMILES stream stops at row 3,250,000).
Replicates = two rows whose molecules are physically identical up to reflection: exact duplicate, enantiomer pair,
isotope-only variant. Diastereomers / unspecified-stereo mates are reported separately and give no bound.
- Distances: with D = mean |d1 - d2| over atom pairs, any predictor that gives both replicates the same answer has
  MAE >= D/2 on them; the Bayes MAE R satisfies D/2 <= R <= D if the two are independent draws.
- Rotatable SPD3 valleys: with A = share of replicate pairs in the same valley, Bayes hit <= (1+sqrt(6A-2))/3
  (three classes), >= A if independent. Positive correlation between the two runs only loosens the useful side.
- Comparator: the accepted M1 500K on the same molecules, restricted to rows >= 550,000 (never seen by it, not dev).
- Population caveat: molecules with replicates are mostly chiral, so not the dev population; compare to M1 on the
  same molecules only.
